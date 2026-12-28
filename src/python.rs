// SPDX-License-Identifier: GPL-3.0-or-later

//! Python bindings (pyo3), built into the `am1-rs-python` distribution as `am1_rs._native`.
//!
//! `am1_rs.native` is the documented face of these functions; what they take and return is
//! described there. Positions and cells come in ångström and cutoffs in Bohr. The molecular
//! functions answer in atomic units and the periodic ones in eV and ångström, with the unit in
//! the name of every key.
//!
//! Every calculation goes through `run`, which releases the interpreter, answers Ctrl-C, turns
//! a panic into an ordinary exception and works in a forked child.

// A `#[pyfunction]`'s parameter list **is** the Python signature: callers pass these by keyword,
// and the defaults in `#[pyo3(signature = ...)]` are part of the published API. Gathering them
// into a struct — the usual remedy for this lint — would replace a documented keyword surface
// with an opaque object that Python callers would then have to construct.
#![allow(clippy::too_many_arguments)]

use crate::constants::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, EV_TO_HARTREE};
use crate::error::Result;
use crate::gradient::closed_form_gradient;
use crate::hessian::{HessianResponse, ResponseChannel, VibrationalModes};
use crate::interrupt::Token;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::optimizer::{optimize as opt_geom, OptOptions};
use crate::params::Am1Parameters;
use crate::pbc::complex::CMatrix;
use crate::pbc::kpoints::KPoint;
use crate::pbc::phonon::{ForceConstants, PhononModes};
use crate::pbc::{KMesh, PbcOptions};
use crate::scf::{run_am1, Am1Options, Am1Result, ScfReference};
use crate::system::{Atom, Molecule};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

fn to_py_err(e: crate::error::Am1Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

/// The process the module was imported in.
static HOME: OnceLock<u32> = OnceLock::new();

/// Run `f` on a thread pool that exists in this process.
///
/// `fork` copies the memory of rayon's global pool and none of its threads, so a child that uses
/// the pool of its parent waits for ever. `multiprocessing` forks by default on Linux up to
/// Python 3.13. A child gets a pool of its own, which its own children in turn do not reuse.
fn in_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    static CHILD: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>> = Mutex::new(None);
    let here = std::process::id();
    if HOME.get().is_none_or(|&home| home == here) {
        return f();
    }
    let pool = {
        let mut slot = CHILD.lock().unwrap_or_else(|e| e.into_inner());
        match &*slot {
            Some((pid, pool)) if *pid == here => Some(pool.clone()),
            _ => {
                let pool = rayon::ThreadPoolBuilder::new().build().ok().map(Arc::new);
                // The parent's pool is not this process's to shut down: joining threads that do
                // not exist would hang here instead.
                std::mem::forget(slot.take());
                *slot = pool.clone().map(|p| (here, p));
                pool
            }
        }
    };
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Run a calculation with the interpreter released.
///
/// The work is done on a thread of its own while this one asks the interpreter for signals, which
/// only the main thread is told about. A Ctrl-C stops the calculation at its next iteration and
/// comes out as `KeyboardInterrupt`; a panic comes out as `RuntimeError`, which `except
/// Exception` catches, unlike pyo3's own `PanicException`.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> Result<T> + Send) -> PyResult<T> {
    const STACK: usize = 16 << 20;
    const LOOK: Duration = Duration::from_millis(50);
    let token = Token::new();
    let mut signal: Option<PyErr> = None;
    let outcome = py.detach(|| {
        std::thread::scope(|scope| {
            let (done, finished) = channel();
            let token = &token;
            let worker = std::thread::Builder::new()
                .name("am1-rs".to_string())
                .stack_size(STACK)
                .spawn_scoped(scope, move || {
                    let result = catch_unwind(AssertUnwindSafe(|| in_pool(|| token.scope(f))));
                    // Nobody is there to listen only if the scope is unwinding.
                    let _ = done.send(());
                    result
                })?;
            while finished.recv_timeout(LOOK) == Err(RecvTimeoutError::Timeout) {
                if signal.is_none() {
                    signal = Python::try_attach(|py| py.check_signals().err()).flatten();
                    if signal.is_some() {
                        token.stop();
                    }
                }
            }
            Ok::<_, std::io::Error>(worker.join())
        })
    });
    if let Some(signal) = signal {
        return Err(signal);
    }
    let panicked = |payload: Box<dyn std::any::Any + Send>| {
        let what = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        PyRuntimeError::new_err(format!(
            "internal error in am1-rs, please report it: {what}"
        ))
    };
    match outcome {
        Ok(Ok(Ok(result))) => result.map_err(to_py_err),
        Ok(Ok(Err(payload))) | Ok(Err(payload)) => Err(panicked(payload)),
        Err(e) => Err(PyRuntimeError::new_err(format!(
            "cannot start a thread: {e}"
        ))),
    }
}

/// Parse the `reference` string into an [`ScfReference`]. Accepts (case-insensitive) `"auto"`,
/// `"rhf"`/`"r"`/`"restricted"`, and `"uhf"`/`"u"`/`"unrestricted"`.
fn parse_reference(s: &str) -> PyResult<ScfReference> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => Ok(ScfReference::Auto),
        "rhf" | "r" | "restricted" => Ok(ScfReference::Restricted),
        "uhf" | "u" | "unrestricted" => Ok(ScfReference::Unrestricted),
        other => Err(value_error(format!(
            "invalid reference '{other}': expected 'auto', 'rhf', or 'uhf'"
        ))),
    }
}

/// Resolve the parameter set named by `method` (`"am1"`, `"rm1"`, …).
///
/// The method travels *with* the parameters rather than in [`Am1Options`], so every downstream
/// branch (core–core corrections, element coverage, the reported method name) follows from one
/// argument and there is no way to pair RM1 parameters with an AM1 code path.
fn params_for(method: &str) -> PyResult<Am1Parameters> {
    let m = crate::method::NddoMethod::parse(method).map_err(to_py_err)?;
    Am1Parameters::for_method(m).map_err(to_py_err)
}

fn vector(v: &[f64], what: &str) -> PyResult<Vec3> {
    match v {
        &[x, y, z] if x.is_finite() && y.is_finite() && z.is_finite() => Ok(Vec3::new(x, y, z)),
        [_, _, _] => Err(value_error(format!("{what} must be finite, got {v:?}"))),
        _ => Err(value_error(format!("{what} must have three components"))),
    }
}

/// Parse an optional external field given in **atomic units** (Hartree per e·Bohr) into the
/// crate's internal eV per e·Bohr.
///
/// Atomic units because that is this module's convention throughout; the ASE layer takes V/Å and
/// converts at its own boundary. Doing the conversion here, once, is what stops the two surfaces
/// from disagreeing about what "field = 0.01" means.
fn field_from(field: Option<Vec<f64>>) -> PyResult<Option<Vec3>> {
    field
        .map(|f| Ok(vector(&f, "electric_field")? * crate::constants::HARTREE_TO_EV))
        .transpose()
}

/// Where a setting given by name goes.
enum Slot<'a> {
    Float(&'a mut f64),
    Length(&'a mut Option<f64>),
    Count(&'a mut usize),
    Flag(&'a mut bool),
    Field(&'a mut Option<Vec3>),
}

/// Settings that are not spelled out in the signature. One that this calculation does not have is
/// refused, as a misspelled argument would be.
fn apply(given: Option<&Bound<'_, PyDict>>, slots: Vec<(&str, Slot<'_>)>) -> PyResult<()> {
    let Some(given) = given else { return Ok(()) };
    let known: Vec<&str> = slots.iter().map(|(name, _)| *name).collect();
    for key in given.keys() {
        let key: String = key.extract()?;
        if !known.contains(&key.as_str()) {
            return Err(PyTypeError::new_err(format!(
                "got an unexpected keyword argument '{key}'; the further settings here are {}",
                known.join(", ")
            )));
        }
    }
    for (name, slot) in slots {
        let Some(value) = given.get_item(name)? else {
            continue;
        };
        match slot {
            Slot::Float(to) => *to = value.extract()?,
            Slot::Length(to) => *to = value.extract()?,
            Slot::Count(to) => *to = value.extract()?,
            Slot::Flag(to) => *to = value.extract()?,
            Slot::Field(to) => *to = field_from(value.extract()?)?,
        }
    }
    Ok(())
}

/// The settings of the molecular SCF.
fn scf_slots(o: &mut Am1Options) -> Vec<(&'static str, Slot<'_>)> {
    vec![
        ("max_scf", Slot::Count(&mut o.max_scf)),
        ("e_tol", Slot::Float(&mut o.e_tol)),
        ("p_tol", Slot::Float(&mut o.p_tol)),
        ("multipole_cutoff", Slot::Length(&mut o.multipole_cutoff)),
        ("check_stability", Slot::Flag(&mut o.check_stability)),
    ]
}

/// Which further settings a periodic function has a use for. One it has none for is refused with
/// the names of the others, not taken and ignored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Settings {
    /// Those of the k-point SCF.
    Scf,
    /// Those and the ones of the coupled-perturbed solve.
    Response,
    /// Those of the supercell run at Γ behind `phonons`, which is a molecular one.
    Supercell,
}

fn pbc_slots(o: &mut PbcOptions, which: Settings) -> Vec<(&'static str, Slot<'_>)> {
    let mut slots = vec![
        (
            "limit_exchange_to_mesh",
            Slot::Flag(&mut o.limit_exchange_to_mesh),
        ),
        ("ewald", Slot::Flag(&mut o.ewald)),
        ("klopman_ohno_tail", Slot::Flag(&mut o.klopman_ohno_tail)),
        ("check_stability", Slot::Flag(&mut o.check_stability)),
        ("electric_field", Slot::Field(&mut o.electric_field)),
        // Where these two have a place in the signature, they never get here.
        ("smearing_ev", Slot::Float(&mut o.smearing_ev)),
        ("unrestricted", Slot::Flag(&mut o.unrestricted)),
    ];
    if which != Settings::Supercell {
        slots.push(("mixing", Slot::Float(&mut o.mixing)));
        slots.push(("diis_history", Slot::Count(&mut o.diis_history)));
        slots.push(("adaptive", Slot::Flag(&mut o.adaptive)));
        slots.push((
            "allow_odd_electrons",
            Slot::Flag(&mut o.allow_odd_electrons),
        ));
    }
    if which != Settings::Scf {
        slots.push(("cphf_max_iter", Slot::Count(&mut o.cphf_max_iter)));
        slots.push(("cphf_tol", Slot::Float(&mut o.cphf_tol)));
    }
    slots
}

/// The molecular options every entry point builds the same way.
fn molecular_options(
    charge: f64,
    multiplicity: usize,
    reference: &str,
    field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Am1Options> {
    molecular_options_with(charge, multiplicity, reference, field, None, None, advanced)
}

/// [`molecular_options`] with the response solver's limits, for the entry points that run one.
/// `None` keeps [`Am1Options`]'s defaults.
fn molecular_options_with(
    charge: f64,
    multiplicity: usize,
    reference: &str,
    field: Option<Vec<f64>>,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Am1Options> {
    let base = Am1Options::default();
    let mut options = Am1Options {
        charge,
        multiplicity,
        reference: parse_reference(reference)?,
        electric_field: field_from(field)?,
        cphf_max_iter: cphf_max_iter.unwrap_or(base.cphf_max_iter),
        cphf_tol: cphf_tol.unwrap_or(base.cphf_tol),
        ..base
    };
    apply(advanced, scf_slots(&mut options))?;
    Ok(options)
}

/// A matrix as a Python list of rows, times `scale`.
fn scaled_rows(m: &Matrix, scale: f64) -> Vec<Vec<f64>> {
    (0..m.rows)
        .map(|i| (0..m.cols).map(|j| m[(i, j)] * scale).collect())
        .collect()
}

fn matrix_rows(m: &Matrix) -> Vec<Vec<f64>> {
    scaled_rows(m, 1.0)
}

/// Vectors, one row each, times `scale`.
fn vector_rows(v: &[Vec3], scale: f64) -> Vec<[f64; 3]> {
    v.iter().map(|v| (*v * scale).to_array()).collect()
}

fn positions_angstrom(molecule: &Molecule) -> Vec<[f64; 3]> {
    molecule
        .atoms
        .iter()
        .map(|a| (a.position * BOHR_TO_ANGSTROM).to_array())
        .collect()
}

fn build_molecule(
    numbers: &[u8],
    positions: &[Vec<f64>],
    charge: f64,
    multiplicity: usize,
) -> PyResult<Molecule> {
    if numbers.len() != positions.len() {
        return Err(value_error("numbers and positions length mismatch"));
    }
    if multiplicity == 0 {
        return Err(value_error("multiplicity is 2S+1, so at least 1"));
    }
    let atoms = numbers
        .iter()
        .zip(positions)
        .map(|(&z, p)| {
            Ok(Atom {
                z,
                position: vector(p, "each position")? * ANGSTROM_TO_BOHR,
            })
        })
        .collect::<PyResult<_>>()?;
    Ok(Molecule {
        atoms,
        charge,
        multiplicity,
        cell: None,
    })
}

/// Three lattice vectors in ångström, as rows, and which of them are periodic.
fn lattice(cell: &[Vec<f64>], pbc: &[bool]) -> PyResult<crate::lattice::Lattice> {
    let [a, b, c] = cell else {
        return Err(value_error("cell must be three 3-vectors"));
    };
    let &[x, y, z] = pbc else {
        return Err(value_error("pbc must have three entries"));
    };
    let v = |row: &[f64]| Ok::<_, PyErr>(vector(row, "each cell vector")? * ANGSTROM_TO_BOHR);
    crate::lattice::Lattice::from_vectors(v(a)?, v(b)?, v(c)?, [x, y, z]).map_err(to_py_err)
}

/// Three counts of at least one: a k mesh or a supercell.
fn counts(n: (usize, usize, usize), what: &str) -> PyResult<[usize; 3]> {
    let n = [n.0, n.1, n.2];
    if n.contains(&0) {
        return Err(value_error(format!(
            "{what} must be three whole numbers of at least 1, got {n:?}"
        )));
    }
    Ok(n)
}

/// Wavevectors in fractional coordinates; Γ if there are none.
fn q_points_from(q: Option<Vec<Vec<f64>>>) -> PyResult<Vec<KPoint>> {
    q.unwrap_or_else(|| vec![vec![0.0; 3]])
        .iter()
        .map(|q| {
            Ok(KPoint {
                fractional: vector(q, "each q point")?.to_array(),
                weight: 1.0,
            })
        })
        .collect()
}

/// Build the periodic molecule and options every response entry point shares.
///
/// `smearing_ev` is a parameter rather than a hardcoded zero because the ground state a response
/// is built on has to converge before the response means anything, and a small-gap or coarsely
/// sampled system may not converge under sharp aufbau filling. The coupled-perturbed equations
/// solved on top of it assume integer occupations, so it is for reaching a converged insulating
/// state on a coarse mesh, not for describing a metal.
fn periodic_setup(
    numbers: &[u8],
    positions: &[Vec<f64>],
    cell: &[Vec<f64>],
    pbc: &[bool],
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    smearing_ev: f64,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
    which: Settings,
) -> PyResult<(Molecule, Am1Parameters, PbcOptions)> {
    let mut mol = build_molecule(numbers, positions, charge, multiplicity)?;
    mol.cell = Some(lattice(cell, pbc)?);
    let params = params_for(method)?;
    let mut opts = PbcOptions {
        kmesh: KMesh::MonkhorstPack(counts(kpts, "kpts")?),
        // A response must not fold `k` with `−k`: exact for the ground state, wrong for a
        // `q`-point response, and the two share this options struct.
        fold_time_reversal: false,
        realspace_cutoff,
        exchange_cutoff: Some(exchange_cutoff),
        smearing_ev,
        charge,
        multiplicity,
        e_tol,
        p_tol,
        max_scf,
        require_integer_occupations: !allow_fractional_occupations,
        ..PbcOptions::default()
    };
    apply(advanced, pbc_slots(&mut opts, which))?;
    Ok((mol, params, opts))
}

/// The supercell calculation behind `phonons` and `lo_to_frequencies`: a molecule-style run at Γ.
fn supercell_options(o: &PbcOptions) -> PyResult<Am1Options> {
    if o.smearing_ev != 0.0 {
        return Err(value_error(
            "the force constants of a supercell are computed without smearing",
        ));
    }
    Ok(Am1Options {
        reference: match o.unrestricted {
            true => ScfReference::Unrestricted,
            false => ScfReference::Auto,
        },
        charge: o.charge,
        multiplicity: o.multiplicity,
        realspace_cutoff: o.realspace_cutoff,
        exchange_cutoff: o.exchange_cutoff,
        limit_exchange_to_mesh: o.limit_exchange_to_mesh,
        ewald: o.ewald,
        klopman_ohno_tail: o.klopman_ohno_tail,
        electric_field: o.electric_field,
        e_tol: o.e_tol,
        p_tol: o.p_tol,
        max_scf: o.max_scf,
        cphf_max_iter: o.cphf_max_iter,
        cphf_tol: o.cphf_tol,
        check_stability: o.check_stability,
        ..Am1Options::default()
    })
}

/// What every molecular SCF reports, whichever function ran it.
fn set_scf_items(d: &Bound<'_, PyDict>, r: &Am1Result, method: &Am1Parameters) -> PyResult<()> {
    d.set_item("method", method.method.name())?;
    d.set_item("energy_hartree", r.total_ev * EV_TO_HARTREE)?;
    d.set_item("energy_ev", r.total_ev)?;
    d.set_item("heat_of_formation_kcal", r.heat_of_formation_kcal)?;
    d.set_item("electronic_ev", r.electronic_ev)?;
    d.set_item("core_ev", r.core_ev)?;
    // The nuclear half of `−μ·F`; the electronic half is already inside `electronic_ev`. Zero
    // without a field.
    d.set_item("field_nuclear_ev", r.field_nuclear_ev)?;
    d.set_item("charges", &r.charges)?;
    d.set_item("dipole_debye", r.dipole_debye.to_array())?;
    d.set_item("dipole_magnitude", r.dipole_magnitude)?;
    d.set_item("homo_ev", r.homo_ev)?;
    d.set_item("lumo_ev", r.lumo_ev)?;
    d.set_item("homo_beta_ev", r.homo_beta_ev)?;
    d.set_item("lumo_beta_ev", r.lumo_beta_ev)?;
    d.set_item("unrestricted", r.unrestricted)?;
    d.set_item("stable", r.stable)
}

/// The periodic counterpart of [`set_scf_items`].
fn set_pbc_items(d: &Bound<'_, PyDict>, scf: &crate::pbc::PbcResult) -> PyResult<()> {
    d.set_item("energy_ev", scf.total_ev)?;
    d.set_item("energy_hartree", scf.total_ev * EV_TO_HARTREE)?;
    d.set_item("electronic_ev", scf.electronic_ev)?;
    d.set_item("core_ev", scf.core_ev)?;
    d.set_item("band_energy_ev", scf.band_energy_ev)?;
    d.set_item("free_energy_ev", scf.free_energy_ev())?;
    d.set_item("charges", &scf.charges)?;
    d.set_item("fermi_energy_ev", scf.fermi_energy_ev)?;
    d.set_item("entropy_ev", scf.entropy_ev)?;
    d.set_item("k_points", scf.k_points)?;
    d.set_item("max_image_overlap", scf.max_image_overlap)?;
    d.set_item("unrestricted", scf.unrestricted)?;
    d.set_item("stable", scf.stable)?;
    d.set_item("charged_cell_warning", scf.charged_cell_warning.as_deref())
}

/// What a net charge does to the result, for a response that comes without its SCF.
fn set_charge_warning(d: &Bound<'_, PyDict>, mol: &Molecule, o: &PbcOptions) -> PyResult<()> {
    let n = mol.cell.map_or(0, |c| c.n_periodic());
    let warning = crate::pbc::scf::charged_cell_warning(o.charge, n, o.ewald);
    d.set_item("charged_cell_warning", warning)
}

/// Forces and stress of a periodic calculation, in eV and ångström.
///
/// The stress is an energy per periodic measure (a volume, an area or a length), so its
/// conversion is (Bohr per Å)^d with `d` the number of periodic directions. The same numbers in
/// eV/Bohr^d are beside it.
fn set_pbc_gradient_items(
    d: &Bound<'_, PyDict>,
    g: &crate::pbc::PbcGradient,
    n_periodic: usize,
) -> PyResult<()> {
    d.set_item(
        "forces_ev_per_angstrom",
        vector_rows(&g.forces, ANGSTROM_TO_BOHR),
    )?;
    let scale = ANGSTROM_TO_BOHR.powi(n_periodic as i32);
    d.set_item("stress_voigt", g.stress_voigt().map(|v| v * scale))?;
    let columns = g.stress.col.map(|c| (c * scale).to_array());
    d.set_item(
        "stress_matrix",
        [0, 1, 2].map(|row| [0, 1, 2].map(|col| columns[col][row])),
    )?;
    d.set_item("stress_voigt_ev_per_bohr", g.stress_voigt())
}

/// A supercell's or a mesh's complex vectors: one matrix per q point, columns are modes.
fn set_phonon_vectors(d: &Bound<'_, PyDict>, solved: &[PhononModes]) -> PyResult<()> {
    let halves = |pick: fn(&PhononModes) -> &CMatrix| {
        let re: Vec<_> = solved.iter().map(|m| matrix_rows(&pick(m).re)).collect();
        let im: Vec<_> = solved.iter().map(|m| matrix_rows(&pick(m).im)).collect();
        (re, im)
    };
    let (re, im) = halves(|m| &m.polarization);
    d.set_item("polarization_re", re)?;
    d.set_item("polarization_im", im)?;
    let (re, im) = halves(|m| &m.displacements);
    d.set_item("displacements_re", re)?;
    d.set_item("displacements_im", im)
}

fn set_q_items(d: &Bound<'_, PyDict>, q: &[KPoint], modes: &[PhononModes]) -> PyResult<()> {
    d.set_item(
        "q_points",
        q.iter().map(|q| q.fractional).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "frequencies_cm",
        modes.iter().map(|m| &m.frequencies_cm).collect::<Vec<_>>(),
    )
}

fn set_hessian_items(d: &Bound<'_, PyDict>, h: &Matrix) -> PyResult<()> {
    d.set_item("hessian_hartree_per_bohr2", scaled_rows(h, EV_TO_HARTREE))?;
    d.set_item(
        "hessian_ev_per_angstrom2",
        scaled_rows(h, ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR),
    )?;
    d.set_item("ndof", h.rows)
}

/// The `VibrationalModes` fields, under the same keys everywhere.
fn set_mode_items(d: &Bound<'_, PyDict>, vib: &VibrationalModes) -> PyResult<()> {
    d.set_item("frequencies_cm", &vib.frequencies_cm)?;
    d.set_item("eigenvalues", &vib.eigenvalues)?;
    d.set_item("modes", matrix_rows(&vib.modes))?;
    d.set_item(
        "cartesian_displacements",
        matrix_rows(&vib.cartesian_displacements),
    )?;
    d.set_item(
        "translation_rotation_overlap",
        &vib.translation_rotation_overlap,
    )?;
    // The rigid-body directions are projected out before the diagonalization, so
    // `frequencies_cm` is `3N − rigid_body_count` long and holds vibrations only. These two say
    // what was removed: the count (6, 5 for a linear molecule, 3 for an atom) and the curvature
    // left in each removed direction, which is zero only at a stationary point.
    d.set_item("rigid_body_count", vib.rigid_body_count)?;
    d.set_item("rigid_body_frequencies_cm", &vib.rigid_body_frequencies_cm)?;
    // The unprojected `3N` spectrum, so the projection can be checked rather than taken on trust.
    d.set_item("all_frequencies_cm", &vib.all_frequencies_cm)?;
    d.set_item("all_eigenvalues", &vib.all_eigenvalues)
}

fn set_ir_items(d: &Bound<'_, PyDict>, s: &crate::ir::IrSpectrum) -> PyResult<()> {
    // The raw tensor: 3 rows (dipole component) by 3N columns (atom, axis), in units of e.
    d.set_item("dipole_derivatives", matrix_rows(&s.dipole_derivatives))?;
    d.set_item("intensities_km_per_mol", &s.intensities_km_per_mol)?;
    // Per mode, which keeps the transition dipole's *direction*: the intensity throws it away,
    // and a polarized measurement sees it.
    d.set_item(
        "mode_dipole_derivatives",
        matrix_rows(&s.mode_dipole_derivatives),
    )?;
    let bands = s.vibrational_bands(0.5);
    d.set_item(
        "vibrational_modes",
        bands.iter().map(|(k, _, _)| *k).collect::<Vec<_>>(),
    )?;
    set_mode_items(d, &s.modes)
}

fn set_response_items(d: &Bound<'_, PyDict>, r: &HessianResponse) -> PyResult<()> {
    let blocks = |b: &[Matrix]| b.iter().map(matrix_rows).collect::<Vec<_>>();
    let sizes = |c: &ResponseChannel| (c.occupied.cols, c.virtuals.cols);
    d.set_item("u_ov", blocks(&r.alpha.u_ov))?;
    d.set_item("g_ov", blocks(&r.alpha.g_ov))?;
    let (occupied, virtuals) = sizes(&r.alpha);
    d.set_item("n_occupied", occupied)?;
    d.set_item("n_virtual", virtuals)?;
    if let Some(b) = &r.beta {
        d.set_item("beta_u_ov", blocks(&b.u_ov))?;
        d.set_item("beta_g_ov", blocks(&b.g_ov))?;
        let (occupied, virtuals) = sizes(b);
        d.set_item("beta_n_occupied", occupied)?;
        d.set_item("beta_n_virtual", virtuals)?;
    }
    Ok(())
}

/// `3N` AO-basis matrices: the largest array in the calculation.
fn set_response_density(d: &Bound<'_, PyDict>, r: &HessianResponse) -> PyResult<()> {
    let dp: Vec<_> = (0..r.ndof())
        .map(|j| matrix_rows(&r.response_density(j)))
        .collect();
    d.set_item("response_density", dp)
}

fn cphf_iterations(r: &HessianResponse) -> Vec<usize> {
    r.cphf.iter().map(|o| o.iterations).collect()
}

/// An SCF that did not converge is an error here: the numbers would look like any others.
fn converged(scf: &crate::pbc::PbcResult) -> Result<()> {
    if scf.converged {
        return Ok(());
    }
    Err(crate::error::Am1Error::InvalidInput(format!(
        "periodic SCF did not converge in {} iterations. Where bands cross or nearly cross the \
             Fermi level, more k points (kpts) or some smearing (smearing_ev, in ASE \
             smearing) help",
        scf.iterations
    )))
}

/// One SCF: energy, charges, dipole and frontier orbitals of a molecule.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, **advanced))]
fn single_point(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options(charge, multiplicity, reference, electric_field, advanced)?;
    let r = run(py, || run_am1(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    set_scf_items(&d, &r, &params)?;
    d.set_item("converged", r.converged)?;
    d.set_item("iterations", r.iterations)?;
    Ok(d.into())
}

/// Energy, nuclear gradient and everything [`single_point`] reports, from one SCF.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, **advanced))]
fn gradient(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options(charge, multiplicity, reference, electric_field, advanced)?;
    let g = run(py, || closed_form_gradient(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    set_scf_items(&d, &g.scf, &params)?;
    d.set_item("converged", g.scf.converged)?;
    d.set_item("iterations", g.scf.iterations)?;
    d.set_item(
        "gradient_hartree_per_bohr",
        vector_rows(&g.gradient, EV_TO_HARTREE),
    )?;
    d.set_item(
        "gradient_ev_per_angstrom",
        vector_rows(&g.gradient, ANGSTROM_TO_BOHR),
    )?;
    d.set_item(
        "max_gradient_hartree_per_bohr",
        g.max_gradient * EV_TO_HARTREE,
    )?;
    Ok(d.into())
}

/// Periodic single point with forces and stress.
///
/// `cell` is three lattice vectors in ångström; `pbc` is three booleans, so one entry point
/// covers a chain, a slab and a crystal. `kpts` is the Monkhorst–Pack mesh.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(1, 1, 1), charge=0.0, multiplicity=1, unrestricted=false, smearing_ev=0.0, realspace_cutoff=40.0, exchange_cutoff=20.0, method="am1", e_tol=1.0e-8, p_tol=1.0e-7, max_scf=300, mixing=0.3, electric_field=None, **advanced))]
fn pbc_point(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    unrestricted: bool,
    smearing_ev: f64,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    method: &str,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    mixing: f64,
    electric_field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    // `mixing` and `electric_field` have places of their own in this signature.
    let (mol, params, mut opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        smearing_ev,
        false,
        advanced,
        Settings::Scf,
    )?;
    // Folding `k` with `−k` is exact for the energy, the forces and the stress.
    opts.fold_time_reversal = true;
    opts.unrestricted = unrestricted;
    opts.mixing = mixing;
    opts.electric_field = field_from(electric_field)?;
    let (scf, grad) = run(py, || {
        let (scf, grad) = crate::pbc::pbc_energy_and_gradient(&mol, &params, &opts)?;
        converged(&scf)?;
        Ok((scf, grad))
    })?;
    let n_periodic = mol.cell.map_or(0, |c| c.n_periodic());
    let d = PyDict::new(py);
    set_pbc_items(&d, &scf)?;
    set_pbc_gradient_items(&d, &grad, n_periodic)?;
    d.set_item("max_gradient_ev_per_bohr", grad.max_gradient)?;
    d.set_item("converged", scf.converged)?;
    d.set_item("iterations", scf.iterations)?;
    d.set_item("n_periodic", n_periodic)?;
    d.set_item("method", params.method.name())?;
    Ok(d.into())
}

/// Divide-and-conquer SCF, with forces (and stress under a cell), and optionally a relaxation.
/// Returns eV / Å.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", core_size=12, buffer_radius=11.0, smearing_ev=0.05, e_tol=1.0e-7, p_tol=1.0e-6, max_scf=300, mixing=0.4, gap_warn_ev=0.5, forces=true, multipole_cutoff=None, electric_field=None, cell=None, pbc=None, realspace_cutoff=None, exchange_cutoff=None, optimize=false, opt_max_iter=None, opt_gtol=None, **advanced))]
fn divide_conquer(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    core_size: usize,
    buffer_radius: f64,
    smearing_ev: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    mixing: f64,
    gap_warn_ev: f64,
    forces: bool,
    multipole_cutoff: Option<f64>,
    electric_field: Option<Vec<f64>>,
    cell: Option<Vec<Vec<f64>>>,
    pbc: Option<Vec<bool>>,
    realspace_cutoff: Option<f64>,
    exchange_cutoff: Option<f64>,
    optimize: bool,
    opt_max_iter: Option<usize>,
    opt_gtol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    use crate::divide_conquer::{
        divide_conquer_gradient, divide_conquer_stress, optimize_divide_conquer,
        run_divide_conquer, DcOptions,
    };
    use crate::fermi::Filling;

    let mut mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let mut opts = Am1Options {
        multipole_cutoff,
        ..molecular_options(charge, multiplicity, reference, electric_field, None)?
    };
    if !(smearing_ev.is_finite() && smearing_ev >= 0.0) {
        return Err(value_error(format!(
            "smearing_ev must be zero or positive, got {smearing_ev}"
        )));
    }
    if !optimize && (opt_max_iter.is_some() || opt_gtol.is_some()) {
        return Err(value_error(
            "opt_max_iter and opt_gtol are for a relaxation: pass optimize=True as well",
        ));
    }
    for (name, cutoff) in [
        ("realspace_cutoff", realspace_cutoff),
        ("exchange_cutoff", exchange_cutoff),
    ] {
        if let Some(r) = cutoff.filter(|r| !(r.is_finite() && *r > 0.0)) {
            return Err(value_error(format!(
                "{name} must be a positive, finite number, got {r}"
            )));
        }
    }
    let mut dc_opts = DcOptions {
        core_size,
        buffer_radius,
        filling: if smearing_ev > 0.0 {
            Filling::Fermi { kt: smearing_ev }
        } else {
            Filling::Aufbau
        },
        max_scf,
        e_tol,
        p_tol,
        mixing,
        gap_warn_ev,
        ..DcOptions::default()
    };
    apply(
        advanced,
        vec![
            ("search_states", Slot::Flag(&mut dc_opts.search_states)),
            (
                "limit_exchange_to_mesh",
                Slot::Flag(&mut opts.limit_exchange_to_mesh),
            ),
            ("ewald", Slot::Flag(&mut opts.ewald)),
            ("klopman_ohno_tail", Slot::Flag(&mut opts.klopman_ohno_tail)),
        ],
    )?;
    // The subsystem buffers are built from the image-aware pair list, so a cell needs the same
    // real-space and exchange cutoffs the periodic SCF uses.
    match (cell, pbc) {
        (Some(cell), Some(pbc)) => {
            let cell = lattice(&cell, &pbc)?;
            // Without a periodic direction it is a molecule, whose exchange has no cutoff.
            if cell.n_periodic() > 0 {
                mol.cell = Some(cell);
                opts.realspace_cutoff = realspace_cutoff.unwrap_or(40.0);
                opts.exchange_cutoff = Some(exchange_cutoff.unwrap_or(20.0));
            }
        }
        (None, None) => {}
        _ => {
            return Err(value_error(
                "cell and pbc must be given together: a lattice without a periodicity flag, or \
                 the reverse, is ambiguous",
            ))
        }
    }
    if mol.cell.is_none() && (realspace_cutoff.is_some() || exchange_cutoff.is_some()) {
        return Err(value_error(
            "realspace_cutoff and exchange_cutoff are for a periodic cell",
        ));
    }
    let unconverged = |iterations: usize| {
        crate::error::Am1Error::InvalidInput(format!(
            "divide-and-conquer SCF did not converge in {iterations} iterations"
        ))
    };

    // `optimize` is a flag here rather than a second function: a relaxation takes two extra
    // numbers and returns the same dictionary plus how it went.
    let (mol, r, gradient, stress, relaxation) = run(py, || {
        let (mol, r, relaxation) = if optimize {
            let opt = OptOptions {
                max_iter: opt_max_iter.unwrap_or(200),
                gtol: opt_gtol.unwrap_or(1.0e-3),
                ..Default::default()
            };
            let res = optimize_divide_conquer(&mol, &params, &opts, &dc_opts, &opt)?;
            let force = res.trajectory.last().map_or(0.0, |s| s.max_gradient);
            let how = (res.converged, res.iterations, force, res.termination);
            (res.molecule, res.dc, Some(how))
        } else {
            let r = run_divide_conquer(&mol, &params, &opts, &dc_opts)?;
            (mol, r, None)
        };
        if !r.converged {
            return Err(unconverged(r.iterations));
        }
        let gradient = match forces {
            true => Some(divide_conquer_gradient(&mol, &params, &opts, &r)?),
            false => None,
        };
        let stress = match forces && mol.cell.is_some() {
            true => Some(divide_conquer_stress(&mol, &params, &opts, &r)?),
            false => None,
        };
        Ok((mol, r, gradient, stress, relaxation))
    })?;

    let d = PyDict::new(py);
    d.set_item("energy_ev", r.total_ev)?;
    d.set_item("energy_hartree", r.total_ev * EV_TO_HARTREE)?;
    d.set_item("free_energy_ev", r.free_energy_ev())?;
    d.set_item("heat_of_formation_kcal", r.heat_of_formation_kcal)?;
    d.set_item("electronic_ev", r.electronic_ev)?;
    d.set_item("core_ev", r.core_ev)?;
    d.set_item("converged", r.converged)?;
    d.set_item("positions_angstrom", positions_angstrom(&mol))?;
    if let Some((converged, steps, max_force, termination)) = relaxation {
        d.set_item("opt_converged", converged)?;
        d.set_item("opt_iterations", steps)?;
        d.set_item("max_force_ev_per_bohr", max_force)?;
        d.set_item("opt_termination", termination.to_string())?;
    }
    match (gradient, stress) {
        (Some(gradient), Some(stress)) => {
            let g = crate::pbc::PbcGradient {
                forces: gradient.iter().map(|g| *g * -1.0).collect(),
                max_gradient: 0.0,
                gradient,
                stress,
            };
            set_pbc_gradient_items(&d, &g, mol.cell.map_or(0, |c| c.n_periodic()))?;
        }
        (Some(gradient), None) => d.set_item(
            "forces_ev_per_angstrom",
            vector_rows(&gradient, -ANGSTROM_TO_BOHR),
        )?,
        _ => {}
    }
    d.set_item("charges", &r.charges)?;
    d.set_item("fermi_energy_ev", r.fermi_energy_ev)?;
    d.set_item("fermi_energies_ev", &r.fermi_energies_ev)?;
    d.set_item("entropy_ev", r.entropy_ev)?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("residual", r.residual)?;
    d.set_item("unrestricted", r.unrestricted)?;
    d.set_item("homo_lumo_gap_ev", r.homo_lumo_gap_ev)?;
    d.set_item("small_gap_warning", r.small_gap_warning.as_deref())?;
    d.set_item("charged_cell_warning", r.charged_cell_warning.as_deref())?;
    // The scaling counters, because the whole point of the method is a claim about cost, and a
    // claim should be inspectable from the result.
    d.set_item("subsystems", r.subsystems)?;
    d.set_item("largest_subsystem_aos", r.largest_subsystem_aos)?;
    d.set_item("diagonalization_work", r.diagonalization_work)?;
    d.set_item("coulomb_work", r.coulomb_work)?;
    d.set_item("exchange_work", r.exchange_work)?;
    d.set_item("retained_density_blocks", r.retained_density_blocks)?;
    // The DIIS history's memory, and what it would have been dense.
    d.set_item("diis_pattern_elements", r.diis_pattern_elements)?;
    d.set_item("dense_triangle_elements", r.dense_triangle_elements)?;
    d.set_item("method", params.method.name())?;
    Ok(d.into())
}

/// Phonons of a periodic system from the force constants of a supercell.
///
/// **No LO–TO splitting here.** A truncated real-space `Φ(T)` cannot carry the dipole–dipole
/// tail; [`lo_to_frequencies`] adds it.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, supercell, q_points=None, charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-10, p_tol=1.0e-9, max_scf=500, enforce_acoustic_sum_rule=true, eigenvectors=false, **advanced))]
fn phonons(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    supercell: (usize, usize, usize),
    q_points: Option<Vec<Vec<f64>>>,
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    enforce_acoustic_sum_rule: bool,
    eigenvectors: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let kpts = (1, 1, 1);
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        false,
        advanced,
        Settings::Supercell,
    )?;
    let repeats = counts(supercell, "supercell")?;
    let supercell = supercell_options(&opts)?;
    let requested = q_points_from(q_points)?;
    let (fc, before, transpose, solved) = run(py, || {
        let mut fc = ForceConstants::from_supercell(&mol, &params, &supercell, repeats)?;
        let before = fc.acoustic_sum_rule_error();
        // The *other* sum rule. The two are independent, and only the pair of them puts three
        // modes at exactly zero; see `enforce_acoustic_sum_rule`.
        let transpose = fc.transpose_asymmetry();
        if enforce_acoustic_sum_rule {
            fc.enforce_acoustic_sum_rule();
        }
        let solved = requested
            .iter()
            .map(|q| fc.modes(*q))
            .collect::<Result<Vec<_>>>()?;
        Ok((fc, before, transpose, solved))
    })?;
    let d = PyDict::new(py);
    set_q_items(&d, &requested, &solved)?;
    d.set_item(
        "commensurate_q",
        fc.commensurate_q()
            .iter()
            .map(|q| q.fractional)
            .collect::<Vec<_>>(),
    )?;
    d.set_item("acoustic_sum_rule_error_before", before)?;
    d.set_item("reference_stable", fc.reference_stable)?;
    d.set_item("acoustic_sum_rule_error", fc.acoustic_sum_rule_error())?;
    d.set_item("transpose_asymmetry_before", transpose)?;
    d.set_item("transpose_asymmetry", fc.transpose_asymmetry())?;
    d.set_item("supercell", repeats)?;
    if eigenvectors {
        set_phonon_vectors(&d, &solved)?;
    }
    d.set_item("method", params.method.name())?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// Phonon frequencies with the **LO–TO splitting** restored, from `Z*` and `ε_∞`.
///
/// Three-dimensional cells only: the non-analytic term `4π(q·Z*)²/(Ω q·ε_∞·q)` is the 3D one and
/// `Ω` must be a volume. The limit `q → 0` depends on the `direction` it is taken along.
///
/// Do **not** compose this with [`dfpt`], whose `D(q)` already carries the long-range monopole
/// channel: applying both counts it twice.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, supercell=(2, 2, 2), direction=(1.0, 0.0, 0.0), q_points=None, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, enforce_acoustic_sum_rule=true, allow_fractional_occupations=false, eigenvectors=false, **advanced))]
fn lo_to_frequencies(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    supercell: (usize, usize, usize),
    direction: (f64, f64, f64),
    q_points: Option<Vec<Vec<f64>>>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    enforce_acoustic_sum_rule: bool,
    allow_fractional_occupations: bool,
    eigenvectors: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    let dir = vector(&[direction.0, direction.1, direction.2], "direction")?;
    if dir.norm() < 1.0e-12 {
        return Err(value_error(
            "direction must be a non-zero vector: the q -> 0 limit of the non-analytic term is \
             direction dependent, which is what LO-TO splitting is",
        ));
    }
    let repeats = counts(supercell, "supercell")?;
    let supercell = supercell_options(&opts)?;
    let requested = q_points_from(q_points)?;
    let measure = mol.cell.map_or(0.0, |c| c.measure());
    let (with, without, z, eps, stable) = run(py, || {
        let mut fc = ForceConstants::from_supercell(&mol, &params, &supercell, repeats)?;
        if enforce_acoustic_sum_rule {
            fc.enforce_acoustic_sum_rule();
        }
        let z = crate::pbc::born_charges(&mol, &params, &opts)?;
        // `(alpha, epsilon)`; the non-analytic term needs the dielectric tensor.
        let eps = crate::pbc::dielectric_tensor(&mol, &params, &opts)?.1;
        let mut with = Vec::with_capacity(requested.len());
        let mut without = Vec::with_capacity(requested.len());
        for q in &requested {
            let split = fc.dynamical_matrix_with_lo_to(*q, dir, &z, &eps, measure)?;
            with.push(fc.modes_of(&split)?);
            without.push(fc.frequencies(*q)?);
        }
        Ok((with, without, z, eps, fc.reference_stable))
    })?;
    let d = PyDict::new(py);
    set_q_items(&d, &requested, &with)?;
    d.set_item("frequencies_cm_no_lo_to", without)?;
    d.set_item("reference_stable", stable)?;
    d.set_item("born_charges", z)?;
    d.set_item("dielectric", eps)?;
    d.set_item("direction", dir.to_array())?;
    d.set_item("supercell", repeats)?;
    if eigenvectors {
        set_phonon_vectors(&d, &with)?;
    }
    d.set_item("method", params.method.name())?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// Analytic force constants at `q = 0` with k-point sampling: the periodic Hessian.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, allow_fractional_occupations=false, **advanced))]
fn pbc_hessian(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    let h = run(py, || crate::pbc::pbc_hessian(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    set_hessian_items(&d, &h)?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// Born effective charges `Z*_{a,αβ}`, in units of `e`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, allow_fractional_occupations=false, **advanced))]
fn born_charges(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    let z = run(py, || crate::pbc::born_charges(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    // The sum rule, reported rather than left to the caller to recompute.
    let sum = [0, 1, 2].map(|a| [0, 1, 2].map(|b| z.iter().map(|t| t[a][b]).sum::<f64>()));
    d.set_item("born_charges", z)?;
    d.set_item("acoustic_sum_rule_error", sum)?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// Clamped-ion polarizability `α` (Bohr³), in **any** periodic dimensionality.
///
/// The same `α` [`dielectric`] returns, without the `ε_∞` conversion, which needs a volume.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, allow_fractional_occupations=false, **advanced))]
fn polarizability(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    let alpha = run(py, || crate::pbc::polarizability(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    d.set_item("polarizability_bohr3", alpha)?;
    d.set_item("measure", mol.cell.map(|c| c.measure()))?;
    d.set_item("n_periodic", mol.cell.map(|c| c.n_periodic()))?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// The macroscopic longitudinal dielectric function `ε(q)` along `q` (Cartesian, inverse Bohr),
/// in any dimensionality.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, q, chain_radius=None, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, allow_fractional_occupations=false, **advanced))]
fn dielectric_function(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    q: Vec<f64>,
    chain_radius: Option<f64>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<f64> {
    let q = vector(&q, "q")?;
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    run(py, || {
        crate::pbc::dielectric_function(&mol, &params, &opts, q, chain_radius)
    })
}

/// Berry-phase polarization: `P = P_electronic + P_ionic`, modulo the quantum `e a_α/Ω`.
///
/// Three-dimensional, restricted cells only. `strings` is the number of k points per Berry-phase
/// string, resampled independently of `kpts`, which samples the transverse directions.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(2, 2, 2), strings=8, charge=0.0, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, **advanced))]
fn polarization(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    strings: usize,
    charge: f64,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        1,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        false,
        advanced,
        Settings::Scf,
    )?;
    let r = run(py, || {
        crate::pbc::berry::berry_polarization(&mol, &params, &opts, strings)
    })?;
    let d = PyDict::new(py);
    d.set_item("polarization", r.total.to_array())?;
    d.set_item("electronic", r.electronic.to_array())?;
    d.set_item("ionic", r.ionic.to_array())?;
    d.set_item("phase_turns", r.phase)?;
    d.set_item("quantum", r.quantum.map(|q| q.to_array()))?;
    d.set_item("string_length", r.string_length)?;
    d.set_item("charged_cell_warning", r.charged_cell_warning)?;
    Ok(d.into())
}

/// A finite electric field **along** a periodic direction, by the Berry-phase electric enthalpy.
///
/// `field` is in atomic units (Hartree per e·Bohr). A field orthogonal to every lattice vector is
/// an ordinary `F·R` calculation: `pbc_point(..., electric_field=...)`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, field, kpts=(4, 4, 4), charge=0.0, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, max_outer=60, outer_tol=1.0e-8, outer_mixing=0.5, **advanced))]
fn finite_field(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    field: Vec<f64>,
    kpts: (usize, usize, usize),
    charge: f64,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    max_outer: usize,
    outer_tol: f64,
    outer_mixing: f64,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let f = field_from(Some(field))?
        .ok_or_else(|| value_error("finite_field needs a three-component field"))?;
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        1,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        false,
        advanced,
        Settings::Scf,
    )?;
    let ff = crate::pbc::FiniteFieldOptions {
        tol: outer_tol,
        max_iter: max_outer,
        mixing: outer_mixing,
    };
    let r = run(py, || {
        crate::pbc::run_finite_field(&mol, &params, &opts, f, &ff)
    })?;
    let d = PyDict::new(py);
    d.set_item("energy_ev", r.scf.total_ev)?;
    d.set_item("enthalpy_ev", r.enthalpy_ev)?;
    d.set_item("polarization", r.polarization.to_array())?;
    d.set_item("electronic", r.electronic_polarization.to_array())?;
    d.set_item("ionic", r.ionic_polarization.to_array())?;
    d.set_item("phase_turns", r.phase)?;
    d.set_item("charges", &r.scf.charges)?;
    d.set_item("outer_iterations", r.iterations)?;
    d.set_item("scf_iterations", r.scf.iterations)?;
    d.set_item("converged", r.converged)?;
    d.set_item("charged_cell_warning", r.scf.charged_cell_warning)?;
    Ok(d.into())
}

/// Clamped-ion polarizability `α` (Bohr³) and the electronic dielectric tensor `ε_∞` of a
/// three-dimensional cell.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, allow_fractional_occupations=false, **advanced))]
fn dielectric(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    let (alpha, epsilon) = run(py, || crate::pbc::dielectric_tensor(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    d.set_item("polarizability_bohr3", alpha)?;
    d.set_item("epsilon_infinity", epsilon)?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// `ε_∞` for a **slab or a chain**, given the extent you assign to the material.
///
/// Exactly one of `slab_thickness` (Bohr, for a 2D-periodic cell) or `wire_cross_section` (Bohr²,
/// for a 1D-periodic cell) is required. There is no default: a supercell says where the atoms are,
/// not where the material stops, and every choice here changes `ε`.
///
/// The conversion is not a division. `α` is the response to the **external** field — the
/// depolarizing field the induced charges make is already inside it — so it is
/// `ε = 1 + 4πχ/(1 − 4πNχ)` with `χ = α/(measure · extent)` and `N` the depolarization factor of
/// the assumed body: `0` in a slab's plane and along a wire, `1` along a slab normal, `1/2`
/// transverse to a wire's circular section.
///
/// Returned alongside `epsilon_infinity` are the two combinations that do **not** depend on the
/// choice, and which are what a low-dimensional calculation can report without one:
///
/// ```text
/// sheet_susceptibility     = 4π α_∥ / measure = (ε_∥ − 1) · extent
/// inverse_sheet_response   = 4π α_⊥ / measure = (1 − 1/ε_⊥) · extent
/// ```
///
/// Both are **scalars**, and `α_∥` in them is the *mean* over the two-dimensional half — the plane
/// for a slab, the transverse pair for a wire. The identities above hold per direction against the
/// returned tensor, and coincide with these scalars only when the response is isotropic there;
/// water on a square lattice is already 7 % anisotropic in plane. Take the tensor when the
/// direction matters and these when quoting one number.
///
/// Half the first is the Rytova–Keldysh screening length of the layer. `axis_mixing` reports how
/// much of `α` couples the distinguished axis to its complement, which the split drops; it is zero
/// whenever that axis is a principal axis of the response, and any symmetry at all makes it so.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, slab_thickness=None, wire_cross_section=None, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, allow_fractional_occupations=false, **advanced))]
fn dielectric_with_extent(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    slab_thickness: Option<f64>,
    wire_cross_section: Option<f64>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    use crate::pbc::ExtentConvention;
    let extent =
        match (slab_thickness, wire_cross_section) {
            (Some(d), None) => ExtentConvention::SlabThickness(d),
            (None, Some(s)) => ExtentConvention::WireCrossSection(s),
            (None, None) => return Err(PyValueError::new_err(
                "pass `slab_thickness` (Bohr) for a slab or `wire_cross_section` (Bohr^2) for a \
                 chain. There is no default: the cell does not say where the material stops, and \
                 the number returned is only as meaningful as that choice.",
            )),
            (Some(_), Some(_)) => return Err(PyValueError::new_err(
                "pass one of `slab_thickness` or `wire_cross_section`, not both: they describe \
                 different dimensionalities and carry different units",
            )),
        };
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        0.0,
        allow_fractional_occupations,
        advanced,
        Settings::Response,
    )?;
    let (alpha, epsilon) = run(py, || {
        crate::pbc::dielectric_tensor_with_extent(&mol, &params, &opts, extent)
    })?;

    let cell_ref = mol
        .cell
        .ok_or_else(|| PyValueError::new_err("a dielectric tensor needs a cell"))?;
    let measure = cell_ref.measure();
    let ax = cell_ref.periodic_axes();
    let axis = match extent {
        ExtentConvention::SlabThickness(_) => {
            cell_ref.cell.col[ax[0]].cross(cell_ref.cell.col[ax[1]])
        }
        ExtentConvention::WireCrossSection(_) => cell_ref.cell.col[ax[0]],
    };
    let unit = axis / axis.norm();
    let along = |u: crate::math::Vec3| -> f64 {
        let c = [u.x, u.y, u.z];
        let mut acc = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                acc += c[i] * alpha[i][j] * c[j];
            }
        }
        acc
    };
    // The `N = 0` channel is the plane for a slab and the axis for a wire; the depolarizing one is
    // the other. `α` is symmetric, so the mean over the two-dimensional half is the trace less the
    // distinguished component, halved.
    let trace: f64 = (0..3).map(|i| alpha[i][i]).sum();
    let a_axis = along(unit);
    let a_plane = (trace - a_axis) / 2.0;
    let (a_par, a_perp) = match extent {
        ExtentConvention::SlabThickness(_) => (a_plane, a_axis),
        ExtentConvention::WireCrossSection(_) => (a_axis, a_plane),
    };

    let d = PyDict::new(py);
    d.set_item("polarizability_bohr3", alpha)?;
    d.set_item("epsilon_infinity", epsilon)?;
    d.set_item("extent", extent.value())?;
    d.set_item("measure", measure)?;
    d.set_item("n_periodic", cell_ref.n_periodic())?;
    d.set_item("axis", vec![unit.x, unit.y, unit.z])?;
    d.set_item(
        "sheet_susceptibility",
        4.0 * std::f64::consts::PI * a_par / measure,
    )?;
    d.set_item(
        "inverse_sheet_response",
        4.0 * std::f64::consts::PI * a_perp / measure,
    )?;
    // `2π χ₂D` is the Rytova–Keldysh screening length, and it is a *sheet* quantity — a wire's
    // axial susceptibility is not one, so the key is only present for a slab rather than being
    // filled with a number that would be read as one.
    if matches!(extent, ExtentConvention::SlabThickness(_)) {
        d.set_item(
            "rytova_keldysh_length",
            2.0 * std::f64::consts::PI * a_par / measure,
        )?;
    }
    d.set_item("axis_mixing", crate::pbc::extent_axis_mixing(&alpha, unit))?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// Phonons at arbitrary `q` by density-functional perturbation theory, on the primitive cell.
///
/// On a 3D cell the long-range monopole channel is in `D(q)`, so its limit `q → 0` depends on the
/// direction, and [`lo_to_frequencies`] must not be applied on top.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, q_points, kpts=(2, 2, 2), charge=0.0, multiplicity=1, method="am1", realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-11, p_tol=1.0e-10, max_scf=500, long_range="auto", cpscf_tol=1.0e-8, cpscf_max_iter=200, cpscf_mixing=0.7, smearing_ev=0.0, allow_fractional_occupations=false, **advanced))]
fn dfpt(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    q_points: Vec<Vec<f64>>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    method: &str,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    long_range: &str,
    cpscf_tol: f64,
    cpscf_max_iter: usize,
    cpscf_mixing: f64,
    smearing_ev: f64,
    allow_fractional_occupations: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    use crate::pbc::{DfptOptions, LongRange};
    let (mol, params, opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        smearing_ev,
        allow_fractional_occupations,
        advanced,
        Settings::Scf,
    )?;
    let long_range = match long_range.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => LongRange::Auto,
        "require" => LongRange::Require,
        "off" => LongRange::Off,
        other => {
            return Err(value_error(format!(
                "invalid long_range '{other}': expected 'auto', 'require' or 'off'"
            )))
        }
    };
    let dfpt_opts = DfptOptions {
        long_range,
        cpscf_tol,
        cpscf_max_iter,
        cpscf_mixing,
        ..DfptOptions::default()
    };
    let qs = q_points_from(Some(q_points))?;
    let bands = run(py, || {
        qs.iter()
            .map(|q| crate::pbc::frequencies_dfpt_with(&mol, &params, &opts, &dfpt_opts, *q))
            .collect::<Result<Vec<_>>>()
    })?;
    let d = PyDict::new(py);
    d.set_item(
        "q_points",
        qs.iter().map(|q| q.fractional).collect::<Vec<_>>(),
    )?;
    d.set_item("frequencies_cm", bands)?;
    d.set_item("method", params.method.name())?;
    set_charge_warning(&d, &mol, &opts)?;
    Ok(d.into())
}

/// L-BFGS geometry optimization. Returns optimized positions in ångström.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, **advanced))]
fn optimize(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let mut opts = molecular_options(charge, multiplicity, reference, electric_field, None)?;
    let mut how = OptOptions::default();
    let mut slots = scf_slots(&mut opts);
    slots.push(("max_iter", Slot::Count(&mut how.max_iter)));
    slots.push(("gtol", Slot::Float(&mut how.gtol)));
    apply(advanced, slots)?;
    let res = run(py, || opt_geom(&mol, &params, &opts, &how))?;
    let d = PyDict::new(py);
    set_scf_items(&d, &res.scf, &params)?;
    d.set_item("positions_angstrom", positions_angstrom(&res.molecule))?;
    d.set_item("converged", res.converged)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("termination", res.termination.to_string())?;
    d.set_item("scf_iterations", res.scf.iterations)?;
    d.set_item("scf_converged", res.scf.converged)?;
    d.set_item(
        "max_gradient_ev_per_bohr",
        res.trajectory.last().map(|s| s.max_gradient),
    )?;
    Ok(d.into())
}

/// AM1-BCC partial charges for AMBER.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, **advanced))]
fn am1_bcc(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    // AM1-BCC corrections are fitted to AM1 Mulliken charges, so there is no method to choose.
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Am1Parameters::standard().map_err(to_py_err)?;
    let opts = molecular_options(charge, multiplicity, "auto", None, advanced)?;
    let bcc = run(py, || crate::bcc::am1_bcc_charges(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    // The mol2 text the command line writes with `--mol2-output`.
    d.set_item("mol2", crate::bcc::to_mol2(&mol, &bcc))?;
    d.set_item("charges", bcc.charges)?;
    d.set_item("mulliken", bcc.mulliken)?;
    d.set_item("atom_types", bcc.atom_types)?;
    d.set_item("warnings", bcc.warnings)?;
    Ok(d.into())
}

/// Harmonic vibrational frequencies (cm⁻¹) at the given geometry.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, cphf_max_iter=None, cphf_tol=None, **advanced))]
fn frequencies(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options_with(
        charge,
        multiplicity,
        reference,
        electric_field,
        cphf_max_iter,
        cphf_tol,
        advanced,
    )?;
    let vib = run(py, || {
        crate::hessian::vibrational_analysis(&mol, &params, &opts, 1.0e-3)
    })?;
    let d = PyDict::new(py);
    set_mode_items(&d, &vib)?;
    d.set_item("method", params.method.name())?;
    Ok(d.into())
}

/// Analytic (CPHF) Cartesian Hessian at the given geometry, in Hartree/Bohr² and in eV/Å².
/// Row/column index `3·i + k` is atom `i`, Cartesian axis `k`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, cphf_max_iter=None, cphf_tol=None, **advanced))]
fn hessian(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options_with(
        charge,
        multiplicity,
        reference,
        electric_field,
        cphf_max_iter,
        cphf_tol,
        advanced,
    )?;
    let h = run(py, || {
        crate::hessian::analytic_hessian(&mol, &params, &opts, 1.0e-3)
    })?;
    let d = PyDict::new(py);
    set_hessian_items(&d, &h)?;
    Ok(d.into())
}

/// Orbital energies, coefficients and occupations — the wavefunction as numbers.
///
/// Both spin channels for an unrestricted run. Energies are in **Hartree** (the native surface's
/// convention) and additionally in eV, since orbital energies are conventionally quoted there.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, **advanced))]
fn orbitals(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options(charge, multiplicity, reference, electric_field, advanced)?;
    let r = run(py, || run_am1(&mol, &params, &opts))?;

    let d = PyDict::new(py);
    d.set_item(
        "energies_hartree",
        r.mo_energies
            .iter()
            .map(|e| e * EV_TO_HARTREE)
            .collect::<Vec<_>>(),
    )?;
    d.set_item("energies_ev", r.mo_energies.clone())?;
    // Columns are orbitals, rows are atomic orbitals — the same layout the Rust `Matrix` uses.
    d.set_item("coefficients", matrix_rows(&r.mo_coeff))?;
    d.set_item("n_occupied", r.n_occ)?;
    d.set_item("homo_ev", r.homo_ev)?;
    d.set_item("lumo_ev", r.lumo_ev)?;
    d.set_item("unrestricted", r.unrestricted)?;
    d.set_item("stable", r.stable)?;
    if let Some(b) = &r.beta {
        d.set_item(
            "beta_energies_hartree",
            b.energies
                .iter()
                .map(|e| e * EV_TO_HARTREE)
                .collect::<Vec<_>>(),
        )?;
        d.set_item("beta_energies_ev", b.energies.clone())?;
        d.set_item("beta_coefficients", matrix_rows(&b.coeff))?;
        d.set_item("beta_n_occupied", b.n_occ)?;
        d.set_item("homo_beta_ev", r.homo_beta_ev)?;
        d.set_item("lumo_beta_ev", r.lumo_beta_ev)?;
    }
    // The AO labels, so a caller can say which coefficient is which without rebuilding the basis.
    let basis = crate::basis::Basis::build(&mol, &params).map_err(to_py_err)?;
    let labels: Vec<(usize, String)> = basis
        .aos
        .iter()
        .map(|ao| {
            let orb = match ao.orb {
                0 => "s",
                1 => "px",
                2 => "py",
                _ => "pz",
            };
            (ao.atom, orb.to_string())
        })
        .collect();
    d.set_item("ao_labels", labels)?;
    d.set_item("method", params.method.name())?;
    Ok(d.into())
}

/// The wavefunction as a **Molden**-format string.
///
/// Write it to a file and open it in a viewer. `basis` selects the section: `"gto"` (the default)
/// writes a fitted Gaussian expansion of the Slater functions, which is what every viewer reads;
/// `"sto"` writes the Slater functions themselves, which is exact and which most viewers skip.
/// `primitives` is the expansion length for `"gto"`.
///
/// `deorthogonalize` (default `True`) writes `S^{-1/2} C`, so the coefficients belong to the
/// non-orthogonal functions the file declares rather than to NDDO's implicitly orthogonalized
/// basis. Pass `False` for the raw NDDO coefficients, which is what 0.2.2 and most other NDDO
/// codes emit.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, basis="gto", primitives=None, deorthogonalize=true, **advanced))]
fn molden(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    basis: &str,
    primitives: Option<usize>,
    deorthogonalize: bool,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options(charge, multiplicity, reference, electric_field, advanced)?;
    let section = match basis.trim().to_ascii_lowercase().as_str() {
        "gto" | "gaussian" => {
            crate::molden::MoldenBasis::Gaussian(primitives.unwrap_or(crate::gto::DEFAULT_NGAUSS))
        }
        "sto" | "slater" if primitives.is_some() => {
            return Err(value_error(
                "primitives fits Gaussians to the orbitals; basis='sto' writes the Slater \
                 functions themselves",
            ))
        }
        "sto" | "slater" => crate::molden::MoldenBasis::Slater,
        other => {
            return Err(value_error(format!(
                "invalid molden basis '{other}' (expected 'gto' or 'sto')"
            )))
        }
    };
    let molden_opts = crate::molden::MoldenOptions {
        basis: section,
        deorthogonalize,
    };
    run(py, || {
        let scf = run_am1(&mol, &params, &opts)?;
        crate::molden::to_molden_with(&mol, &params, &scf, &molden_opts)
    })
}

/// L-BFGS geometry optimization under periodic boundary conditions.
///
/// Relaxes the atoms against the k-point forces and, with `relax_cell`, the lattice against the
/// analytic stress. `pressure` is in eV per Bohr^d (`d` = number of periodic directions).
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pbc, kpts=(1, 1, 1), charge=0.0, multiplicity=1, unrestricted=false, method="am1", smearing_ev=0.0, realspace_cutoff=40.0, exchange_cutoff=20.0, e_tol=1.0e-8, p_tol=1.0e-7, max_scf=300, relax_cell=false, pressure=0.0, max_iter=200, gtol=1.0e-3, stress_tol=None, electric_field=None, **advanced))]
fn pbc_optimize(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: Vec<bool>,
    kpts: (usize, usize, usize),
    charge: f64,
    multiplicity: usize,
    unrestricted: bool,
    method: &str,
    smearing_ev: f64,
    realspace_cutoff: f64,
    exchange_cutoff: f64,
    e_tol: f64,
    p_tol: f64,
    max_scf: usize,
    relax_cell: bool,
    pressure: f64,
    max_iter: usize,
    gtol: f64,
    stress_tol: Option<f64>,
    electric_field: Option<Vec<f64>>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    use crate::pbc::optimizer::{optimize_periodic, PbcOptOptions};
    let (mol, params, mut opts) = periodic_setup(
        &numbers,
        &positions,
        &cell,
        &pbc,
        kpts,
        charge,
        multiplicity,
        method,
        realspace_cutoff,
        exchange_cutoff,
        e_tol,
        p_tol,
        max_scf,
        smearing_ev,
        false,
        advanced,
        Settings::Scf,
    )?;
    // A ground-state relaxation has no use for sampling `k` and `−k` separately.
    opts.fold_time_reversal = true;
    opts.unrestricted = unrestricted;
    opts.electric_field = field_from(electric_field)?;
    if stress_tol.is_some() && !relax_cell {
        return Err(value_error("stress_tol is for relax_cell=True"));
    }
    let default = PbcOptOptions::default();
    let settings = PbcOptOptions {
        max_iter,
        gtol,
        relax_cell,
        pressure,
        stress_tol: stress_tol.unwrap_or(default.stress_tol),
        ..default
    };
    let res = run(py, || {
        let res = optimize_periodic(&mol, &params, &opts, &settings)?;
        converged(&res.scf)?;
        Ok(res)
    })?;
    let relaxed = res
        .molecule
        .cell
        .ok_or_else(|| value_error("a periodic optimization must return a cell"))?;
    let d = PyDict::new(py);
    set_pbc_items(&d, &res.scf)?;
    set_pbc_gradient_items(&d, &res.gradient, relaxed.n_periodic())?;
    d.set_item("positions_angstrom", positions_angstrom(&res.molecule))?;
    d.set_item(
        "cell_angstrom",
        relaxed.cell.col.map(|v| (v * BOHR_TO_ANGSTROM).to_array()),
    )?;
    d.set_item("pbc", relaxed.periodic)?;
    d.set_item("pressure", res.gradient.pressure(relaxed.n_periodic()))?;
    d.set_item("converged", res.converged)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("termination", res.termination.to_string())?;
    d.set_item("scf_iterations", res.scf.iterations)?;
    d.set_item("scf_converged", res.scf.converged)?;
    d.set_item("max_force_ev_per_bohr", res.gradient.max_gradient)?;
    d.set_item("method", params.method.name())?;
    Ok(d.into())
}

/// Infrared spectrum: the atomic polar tensor and the mode-resolved intensities.
///
/// It solves the CPHF equations, so it costs an analytic Hessian.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, cphf_max_iter=None, cphf_tol=None, **advanced))]
fn ir_spectrum(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options_with(
        charge,
        multiplicity,
        reference,
        electric_field,
        cphf_max_iter,
        cphf_tol,
        advanced,
    )?;
    let s = run(py, || crate::ir::ir_spectrum(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    set_ir_items(&d, &s)?;
    d.set_item("method", params.method.name())?;
    Ok(d.into())
}

/// The atomic polar tensor `∂μ_α/∂R_{a,β}` on its own, in units of `e`: the molecular
/// counterpart of the Born effective charges. It costs an analytic Hessian.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, cphf_max_iter=None, cphf_tol=None, **advanced))]
fn dipole_derivatives(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options_with(
        charge,
        multiplicity,
        reference,
        electric_field,
        cphf_max_iter,
        cphf_tol,
        advanced,
    )?;
    let apt = run(py, || crate::ir::dipole_derivatives(&mol, &params, &opts))?;
    let d = PyDict::new(py);
    d.set_item("dipole_derivatives", matrix_rows(&apt))?;
    d.set_item("ndof", apt.cols)?;
    Ok(d.into())
}

/// First-order orbital response `U^j_{ai}` — the CPHF coefficients, one block per Cartesian
/// degree of freedom. A by-product of the analytic Hessian, which this runs.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, response_density=false, cphf_max_iter=None, cphf_tol=None, **advanced))]
fn orbital_response(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    response_density: bool,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options_with(
        charge,
        multiplicity,
        reference,
        electric_field,
        cphf_max_iter,
        cphf_tol,
        advanced,
    )?;
    let r = run(py, || {
        crate::hessian::analytic_hessian_with_response(&mol, &params, &opts, 1.0e-3)
    })?;
    let d = PyDict::new(py);
    set_response_items(&d, &r)?;
    d.set_item("ndof", r.ndof())?;
    if response_density {
        set_response_density(&d, &r)?;
    }
    d.set_item("cphf_iterations", cphf_iterations(&r))?;
    d.set_item("hessian_ev_per_bohr2", matrix_rows(&r.hessian))?;
    Ok(d.into())
}

/// The whole vibrational group from **one** SCF and one CPHF solve.
///
/// `hessian`, `frequencies`, `ir_spectrum`, `dipole_derivatives` and `orbital_response` are
/// contractions of the same response; this returns any of them together. `U^j_{ai}` is
/// `O(ndof · n_occ · n_vir)` and the response densities are `O(ndof · nao²)`, so those two are
/// opt-in.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="am1", electric_field=None, hessian=true, frequencies=true, ir=true, orbital_response=false, response_density=false, cphf_max_iter=None, cphf_tol=None, **advanced))]
fn vibrations(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    hessian: bool,
    frequencies: bool,
    ir: bool,
    orbital_response: bool,
    response_density: bool,
    cphf_max_iter: Option<usize>,
    cphf_tol: Option<f64>,
    advanced: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = params_for(method)?;
    let opts = molecular_options_with(
        charge,
        multiplicity,
        reference,
        electric_field,
        cphf_max_iter,
        cphf_tol,
        advanced,
    )?;
    let r = run(py, || {
        crate::hessian::analytic_hessian_with_response(&mol, &params, &opts, 1.0e-3)
    })?;
    let d = PyDict::new(py);
    d.set_item("ndof", r.ndof())?;
    d.set_item("method", params.method.name())?;
    d.set_item("cphf_iterations", cphf_iterations(&r))?;
    if hessian {
        set_hessian_items(&d, &r.hessian)?;
        d.set_item("hessian_ev_per_bohr2", matrix_rows(&r.hessian))?;
    }
    // The infrared spectrum carries the normal modes, so asking for both costs one analysis.
    if ir {
        let s = run(py, || {
            crate::ir::ir_spectrum_from_response(&mol, &params, &r)
        })?;
        set_ir_items(&d, &s)?;
    } else if frequencies {
        let vib = run(py, || {
            crate::hessian::vibrational_analysis_from_hessian(
                &mol,
                r.hessian.clone(),
                opts.electric_field,
            )
        })?;
        set_mode_items(&d, &vib)?;
    }
    if orbital_response {
        set_response_items(&d, &r)?;
    }
    if response_density {
        set_response_density(&d, &r)?;
    }
    Ok(d.into())
}

/// The command line of [`crate::cli`]: exit status, standard output, standard error.
///
/// `program` is the name it goes by in its own messages.
#[pyfunction]
fn cli(py: Python<'_>, program: &str, args: Vec<String>) -> PyResult<(i32, String, String)> {
    run(py, || {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let status = crate::cli::run(program, &args, &mut out, &mut err);
        let text = |bytes: Vec<u8>| String::from_utf8_lossy(&bytes).into_owned();
        Ok((status, text(out), text(err)))
    })
}

/// The model's unit conversions: the CODATA 2018 values MOPAC uses.
///
/// Exported so that no caller has to write them down: a copy of these numbers is a copy that can
/// drift, and a conversion with another value shifts a result without anything failing.
#[pyfunction]
fn constants(py: Python<'_>) -> PyResult<Py<PyAny>> {
    use crate::constants as c;
    let d = PyDict::new(py);
    d.set_item("hartree_to_ev", c::HARTREE_TO_EV)?;
    d.set_item("ev_to_hartree", c::EV_TO_HARTREE)?;
    d.set_item("angstrom_to_bohr", c::ANGSTROM_TO_BOHR)?;
    d.set_item("bohr_to_angstrom", c::BOHR_TO_ANGSTROM)?;
    d.set_item("ev_to_kcal", c::EV_TO_KCAL)?;
    d.set_item("kcal_to_ev", c::KCAL_TO_EV)?;
    d.set_item("au_dipole_to_debye", c::AU_DIPOLE_TO_DEBYE)?;
    // `|dmu/dQ|^2` in D^2 / (A^2 . amu) to km/mol, and an atomic polar tensor in `e` to D/A.
    d.set_item(
        "ir_intensity_km_per_mol",
        crate::ir::IR_INTENSITY_KM_PER_MOL,
    )?;
    d.set_item(
        "e_to_debye_per_angstrom",
        crate::ir::E_TO_DEBYE_PER_ANGSTROM,
    )?;
    Ok(d.into())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = HOME.set(std::process::id());
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(constants, m)?)?;
    m.add_function(wrap_pyfunction!(cli, m)?)?;
    m.add_function(wrap_pyfunction!(single_point, m)?)?;
    m.add_function(wrap_pyfunction!(gradient, m)?)?;
    m.add_function(wrap_pyfunction!(pbc_point, m)?)?;
    m.add_function(wrap_pyfunction!(divide_conquer, m)?)?;
    m.add_function(wrap_pyfunction!(phonons, m)?)?;
    m.add_function(wrap_pyfunction!(lo_to_frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(pbc_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(born_charges, m)?)?;
    m.add_function(wrap_pyfunction!(polarizability, m)?)?;
    m.add_function(wrap_pyfunction!(dielectric_function, m)?)?;
    m.add_function(wrap_pyfunction!(polarization, m)?)?;
    m.add_function(wrap_pyfunction!(finite_field, m)?)?;
    m.add_function(wrap_pyfunction!(dielectric, m)?)?;
    m.add_function(wrap_pyfunction!(dielectric_with_extent, m)?)?;
    m.add_function(wrap_pyfunction!(dfpt, m)?)?;
    m.add_function(wrap_pyfunction!(optimize, m)?)?;
    m.add_function(wrap_pyfunction!(am1_bcc, m)?)?;
    m.add_function(wrap_pyfunction!(frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(hessian, m)?)?;
    m.add_function(wrap_pyfunction!(orbitals, m)?)?;
    m.add_function(wrap_pyfunction!(molden, m)?)?;
    m.add_function(wrap_pyfunction!(pbc_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(ir_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(dipole_derivatives, m)?)?;
    m.add_function(wrap_pyfunction!(orbital_response, m)?)?;
    m.add_function(wrap_pyfunction!(vibrations, m)?)?;
    Ok(())
}
