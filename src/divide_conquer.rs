// SPDX-License-Identifier: GPL-3.0-or-later

//! Divide-and-conquer SCF (Yang 1991; Yang & Lee 1995; Akama, Kobayashi & Nakai 2007).
//!
//! The cost of an SCF is dominated by one `O(N³)` diagonalization of an `N × N` Fock matrix.
//! Divide-and-conquer replaces it with many small ones: the atoms are split into disjoint
//! **core** regions, each core is padded with a **buffer** of nearby atoms, and each resulting
//! subsystem is diagonalized on its own. Because the subsystem size stays fixed as the molecule
//! grows, `Σ_α n_α³` grows linearly in `N` rather than cubically.
//!
//! Three things have to be right for that to be a method rather than a fragmentation heuristic.
//!
//! **The pieces have to add up to one density.** Each subsystem contributes to the global
//! density matrix with the Yang partition weight
//!
//! ```text
//! p^α_μν = ½ (d^α_μ + d^α_ν),     d^α_μ = 1 if μ is on a core atom of α, else 0
//! ```
//!
//! The cores are disjoint and cover every atom, so `Σ_α d^α_μ = 1` and the weights sum to
//! exactly one — *provided* every subsystem that owns half of a block also contains the other
//! half. That is not automatic, and how this module makes it automatic is the subject of
//! [`Subsystem`] below.
//!
//! **The subsystems have to share electrons.** Solved separately, each subsystem would keep
//! whatever electron count it started with, and charge could never flow between them. Instead
//! all subsystem levels are filled against a **single chemical potential**, bisected so that
//! the total electron count comes out right. Each level enters the count with the fraction of
//! it that lives on the core, `n^α_i = Σ_{μ ∈ core α} |c^α_{μi}|²` — no overlap matrix, because
//! NDDO's AO basis is orthonormal. Those fractions are not integers, so the filling is
//! genuinely fractional and [`crate::fermi`] does the work.
//!
//! **The approximation has to be the one being claimed.** The density matrix of a gapped system
//! decays with distance; divide-and-conquer is exactly the statement that it can be truncated.
//! This module truncates it *explicitly*, at the buffer radius, rather than letting the buffer
//! shape decide implicitly — see [`Subsystem`].
//!
//! # What is and is not linear here
//!
//! The diagonalization is `O(N)`. The rest of the SCF is not, and this module measures both
//! rather than asserting the good half. [`DcResult::diagonalization_work`] counts `Σ_α n_α³`
//! and [`DcResult::coulomb_work`] counts the two-centre Coulomb contractions in the Fock build,
//! which stay `O(N²)`: NDDO's two-centre integrals decay as `1/R`, so they cannot be dropped by
//! distance without changing the answer — that needs the Ewald/multipole split, not a cutoff.
//! The two-centre **exchange** does become `O(N)`, and exactly so rather than by approximation,
//! because the truncated density matrix it contracts against is identically zero beyond the
//! buffer radius ([`DcResult::exchange_work`]).
//!
//! `tests/divide_conquer.rs` asserts each of these separately, including the quadratic one.

use rayon::prelude::*;

use crate::basis::Basis;
use crate::error::{Am1Error, Result};
use crate::fermi::{fill, Filling, Level};
use crate::hamiltonian::{build_core_with_neighbors, CoreHamiltonian};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::neighbors::NeighborList;
use crate::params::Am1Parameters;
use crate::scf::{count_electrons, Am1Options, ElectronCount, ScfReference};
use crate::system::Molecule;

/// Controls for the divide-and-conquer SCF.
#[derive(Clone, Debug)]
pub struct DcOptions {
    /// Target number of atoms per **core** region. The partition splits until every region is
    /// at most this size, so regions are between roughly half this and this.
    pub core_size: usize,
    /// Buffer radius in **Bohr**: an atom joins a subsystem when it lies within this distance
    /// of any of that subsystem's core atoms. This is the method's one physical parameter — it
    /// is the distance beyond which the density matrix is taken to vanish — and increasing it
    /// drives the answer towards the full SCF, though not monotonically.
    ///
    /// The energy steps when an atom crosses this distance, or when the partition changes, by an
    /// amount the buffer controls: 1e-2 eV at 8 Bohr and 5e-4 eV at 11 along a stretch of
    /// dodecane. [`optimize_divide_conquer`] holds both fixed while the atoms move; molecular
    /// dynamics needs a buffer wide enough for the step not to matter.
    pub buffer_radius: f64,
    /// How subsystem levels are filled against the common chemical potential.
    ///
    /// Fermi–Dirac by default, and not merely for robustness: the subsystem projections
    /// `n^α_i` are fractional, so the electron count essentially never lands on a level
    /// boundary, and sharp filling would have to hand the remainder to whichever level sorted
    /// first — a discontinuous function of geometry, which dynamics cannot use.
    pub filling: Filling,
    pub max_scf: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    /// Linear mixing fraction applied to the density between iterations, under the DIIS.
    pub mixing: f64,
    /// Below this HOMO–LUMO gap (eV) the result carries a warning in
    /// [`DcResult::small_gap_warning`].
    ///
    /// Divide-and-conquer rests on the density matrix decaying with distance, which is a
    /// property of gapped systems. In a metal it decays algebraically and the buffer would have
    /// to grow with the system, so the linear scaling — and the accuracy — quietly stop being
    /// true. A warning is honest; silently returning a number is not.
    pub gap_warn_ev: f64,
    /// Look for a lower state from several starting densities when the shell is open or the gap
    /// is small, as the full SCF does (on by default). A radical with a degenerate frontier is
    /// electronvolts too high without it.
    pub search_states: bool,
}

impl DcOptions {
    fn validate(&self) -> Result<()> {
        let kt = match self.filling {
            Filling::Aufbau => 0.0,
            Filling::Fermi { kt } => kt,
        };
        let checks = [
            (
                self.core_size >= 1,
                "core_size must be at least 1".to_string(),
            ),
            (
                // Infinity is meaningful: every atom is in every buffer.
                self.buffer_radius > 0.0,
                format!("buffer_radius must be positive, got {}", self.buffer_radius),
            ),
            (
                kt.is_finite() && kt >= 0.0,
                format!("the smearing must be finite and not negative, got {kt}"),
            ),
            (self.max_scf >= 1, "max_scf must be at least 1".to_string()),
            (
                self.e_tol > 0.0
                    && self.e_tol.is_finite()
                    && self.p_tol > 0.0
                    && self.p_tol.is_finite(),
                format!(
                    "e_tol and p_tol must be positive and finite, got {} and {}",
                    self.e_tol, self.p_tol
                ),
            ),
            (
                self.mixing > 0.0 && self.mixing <= 1.0,
                format!("mixing must be above 0 and at most 1, got {}", self.mixing),
            ),
            (
                !self.gap_warn_ev.is_nan(),
                "gap_warn_ev must be a number".to_string(),
            ),
        ];
        match checks.into_iter().find(|(ok, _)| !ok) {
            Some((_, what)) => Err(Am1Error::InvalidInput(format!(
                "divide-and-conquer: {what}"
            ))),
            None => Ok(()),
        }
    }
}

impl Default for DcOptions {
    fn default() -> Self {
        // These are the numbers **every** front end uses: `native.divide_conquer`'s signature,
        // the ASE calculator's parameter dict and the CLI's `--dc` all resolve to them.
        //
        // They used to be a fourth, different set — `core_size: 8`, `buffer_radius: 12.0`,
        // `kt = 0.1`, `max_scf: 200` — while the Python surface defaulted to 12 / 11.0 / 0.05.
        // Nothing failed, because every test passed its own values; what it produced was two
        // command lines that ran different calculations. `am1_rs_cli energy --dc` and
        // `python -m am1_rs energy --dc` on the same file reported Fermi energies of −0.0485 and
        // −0.0945 Hartree, which is the sort of disagreement that reads as a bug in one of them.
        Self {
            core_size: 12,
            buffer_radius: 11.0,
            filling: Filling::Fermi { kt: 0.05 },
            max_scf: 300,
            e_tol: 1.0e-7,
            p_tol: 1.0e-6,
            mixing: 0.4,
            gap_warn_ev: 0.5,
            search_states: true,
        }
    }
}

/// One subsystem: a set of core atoms plus the buffer around them.
///
/// # Why the density is truncated at the buffer radius
///
/// The Yang weights sum to one only if, whenever atom `a` is in the core of α and the block
/// `P_ab` is kept, atom `b` is also inside subsystem α — and symmetrically with the roles of
/// `a` and `b` exchanged, in the subsystem β that owns `b`. With a buffer defined as "within
/// `r_buf` of *any* core atom", that is **not** automatic: `b` can be close to some other core
/// atom of α while being far from `a`, and then β, whose core contains `b`, has no reason to
/// contain `a`. Half the weight for that block would simply go missing.
///
/// This module fixes it at the source: a block `P_ab` is kept **only when `|R_a − R_b| ≤
/// r_buf`**. Then `a` in the core of α forces `b` within `r_buf` of a core atom of α — namely
/// `a` — so `b ∈ α`; and the mirror argument puts `a ∈ β`. The sum rule becomes exact, for
/// every geometry, with no condition on how the partition happened to fall.
///
/// That truncation is not an extra approximation bolted on to make the bookkeeping work. It is
/// the *same* approximation divide-and-conquer already makes — that the density matrix is
/// short-ranged — written down explicitly instead of left to emerge from the buffer's shape.
/// Stating it explicitly is also what lets the exchange become exactly linear-scaling rather
/// than approximately so.
#[derive(Clone, Debug, PartialEq)]
pub struct Subsystem {
    /// Atoms owned by this subsystem, in global indexing. Disjoint across subsystems.
    pub core_atoms: Vec<usize>,
    /// Core plus buffer, sorted, in global indexing.
    pub atoms: Vec<usize>,
    /// Global AO indices of `atoms`, in the same order.
    pub aos: Vec<usize>,
    /// Whether each entry of `aos` is on a core atom. This, not an atom-level flag, is what the
    /// level projection `n^α_i = Σ_{μ ∈ core α} |c_{μi}|²` needs.
    ao_core_flag: Vec<bool>,
    /// `weight[p][q]` — the Yang weight for the atom-pair block, already zeroed outside the
    /// buffer radius. Local indexing into `atoms`.
    weight: Vec<Vec<f64>>,
}

impl Subsystem {
    /// Number of AOs, i.e. the dimension of this subsystem's eigenproblem.
    pub fn nao(&self) -> usize {
        self.aos.len()
    }
}

/// Result of a divide-and-conquer SCF.
#[derive(Clone, Debug)]
pub struct DcResult {
    pub density: Matrix,
    /// `P_α − P_β`, present only for an unrestricted run.
    pub spin_density: Option<Matrix>,
    pub charges: Vec<f64>,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub total_ev: f64,
    pub heat_of_formation_kcal: f64,
    /// Common chemical potential, eV. Unrestricted runs report the α channel here and both in
    /// [`DcResult::fermi_energies_ev`].
    pub fermi_energy_ev: f64,
    /// One chemical potential per spin channel: `[μ]` restricted, `[μ_α, μ_β]` unrestricted.
    ///
    /// Two levels, not one, for a fixed multiplicity: the α and β electron counts are each
    /// fixed by the multiplicity, so each channel is filled to its own count. A single shared
    /// level would let the multiplicity drift.
    pub fermi_energies_ev: Vec<f64>,
    /// `T·S` from the fractional occupations, eV.
    pub entropy_ev: f64,
    pub converged: bool,
    /// Root-mean-square change of the density in the last pass.
    pub residual: f64,
    pub iterations: usize,
    pub unrestricted: bool,
    /// Smallest gap seen across the subsystems, eV, at the common chemical potential. Levels at
    /// the edge of a buffer, which no core has a share in, do not count. Infinite when nothing
    /// lies on one side of the chemical potential, as for a lone hydrogen atom.
    pub homo_lumo_gap_ev: f64,
    /// Set when the gap fell below [`DcOptions::gap_warn_ev`] (see that field for why), or when a
    /// level at the chemical potential is partly occupied.
    pub small_gap_warning: Option<String>,
    /// Set when a periodic cell carries a net charge: what that does to the energy.
    pub charged_cell_warning: Option<String>,

    // ---- scaling counters. Deliberately counters and not timers: a wall clock in a test is a
    // flaky test, and the point of these is to state precisely which parts became linear.
    /// Number of subsystems.
    pub subsystems: usize,
    /// Largest subsystem dimension, in AOs.
    pub largest_subsystem_aos: usize,
    /// `Σ_α n_α³` — the diagonalization work. Linear in the number of atoms.
    pub diagonalization_work: f64,
    /// Two-centre Coulomb contractions per Fock build. **Quadratic**, and stays quadratic.
    pub coulomb_work: usize,
    /// Two-centre exchange contractions per Fock build, i.e. pairs whose density block survives
    /// the truncation. Linear.
    pub exchange_work: usize,
    /// Atom-pair blocks of the global density that are not identically zero.
    pub retained_density_blocks: usize,
    /// AO pairs the DIIS history stores per entry, against `nao(nao+1)/2` for a dense triangle.
    ///
    /// **Linear**, and returned so that the claim can be checked rather than believed. The
    /// divide-and-conquer density is identically zero beyond the buffer radius, so the history
    /// only ever held zeros outside this set; storing the pattern instead makes the dominant
    /// memory term of a large run grow as `N · (atoms within the buffer)` rather than as `N²`.
    /// Compare against [`DcResult::dense_triangle_elements`].
    pub diis_pattern_elements: usize,
    /// `nao(nao+1)/2` — what the history would have cost dense, for comparison. Quadratic.
    pub dense_triangle_elements: usize,
}

impl DcResult {
    /// `E − TS`, the quantity that is variational at finite electronic temperature.
    pub fn free_energy_ev(&self) -> f64 {
        self.total_ev - self.entropy_ev
    }
}

/// Split the atoms into compact, disjoint core regions of about `core_size` atoms each.
///
/// Recursive bisection along whichever axis the group is currently widest in. Two properties
/// matter, and the second one is easy to get wrong.
///
/// **Compact**, because a subsystem's cost is set by how many atoms fall inside the buffer
/// around its core, and a ball-shaped core has a far smaller buffer than a slab-shaped one with
/// the same atom count.
///
/// **Uniform in size**, because the largest subsystem is what the cost is actually paid on.
/// Splitting each group into equal halves until every leaf fits under `core_size` cannot be
/// uniform: the leaf count is forced to a power of two, so 1536 atoms at `core_size = 12` gives
/// 128 cores of exactly 12 while 2187 gives 256 cores of 8.5, and the subsystem size then swings
/// by 20 % from one system size to the next rather than settling. Measured, before this was
/// fixed: largest subsystem 377, 382, 441, 355, 424 AOs across five increasing cluster sizes —
/// no trend, just noise from how the atom count happened to factor.
///
/// So each split is **proportional** instead: the group is divided into the number of parts it
/// will eventually need, and cut so that each side receives its share. Every leaf then holds
/// close to `core_size` atoms whatever the total is.
///
/// Atoms level with each other along the cut (a carbon and its hydrogen in a planar molecule) are
/// told apart by their other coordinates and not by rounding noise, so that moving an atom by
/// 1e-9 does not deal out the cores anew.
pub fn partition_atoms(molecule: &Molecule, core_size: usize) -> Vec<Vec<usize>> {
    let core_size = core_size.max(1);
    let mut out = Vec::new();
    let all: Vec<usize> = (0..molecule.atoms.len()).collect();
    if !all.is_empty() {
        bisect(molecule, all, core_size, &mut out);
    }
    out
}

fn bisect(molecule: &Molecule, mut idx: Vec<usize>, core_size: usize, out: &mut Vec<Vec<usize>>) {
    if idx.len() <= core_size {
        out.push(idx);
        return;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in &idx {
        let p = molecule.atoms[i].position;
        for (axis, v) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo[axis] = lo[axis].min(v);
            hi[axis] = hi[axis].max(v);
        }
    }
    // The longest extent, found by a fold rather than `max_by(..).unwrap()`: there are always
    // exactly three axes, so the `Option` was never `None`, and writing it this way makes that
    // structural instead of a claim the reader has to check.
    let mut axis = 0usize;
    for a in 1..3 {
        // By a margin, so that a square cluster does not choose by its rounding.
        if hi[a] - lo[a] > hi[axis] - lo[axis] + LEVEL {
            axis = a;
        }
    }
    sort_along(molecule, &mut idx, &[axis, (axis + 1) % 3, (axis + 2) % 3]);

    // How many cores this group will become, and how many go to the left. Cutting at
    // `len * left_parts / parts` rather than at the midpoint is what keeps the leaves uniform
    // when `parts` is odd.
    let parts = idx.len().div_ceil(core_size);
    let left_parts = parts / 2;
    let split_at = (idx.len() * left_parts / parts).clamp(1, idx.len() - 1);
    let right = idx.split_off(split_at);
    bisect(molecule, idx, core_size, out);
    bisect(molecule, right, core_size, out);
}

/// Coordinates closer than this (Bohr) count as equal when the atoms are dealt out.
const LEVEL: f64 = 1.0e-3;

/// Sort along `axes[0]`; runs of atoms level with each other are sorted along the next axis.
fn sort_along(molecule: &Molecule, idx: &mut [usize], axes: &[usize]) {
    let Some((&axis, rest)) = axes.split_first() else {
        idx.sort_unstable();
        return;
    };
    let key = |i: usize| molecule.atoms[i].position.get(axis);
    idx.sort_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
    let mut from = 0;
    while from < idx.len() {
        let mut to = from + 1;
        while to < idx.len() && key(idx[to]) - key(idx[to - 1]) < LEVEL {
            to += 1;
        }
        sort_along(molecule, &mut idx[from..to], rest);
        from = to;
    }
}

/// Build the subsystems: each core plus every atom within `buffer_radius` of one of its cores.
pub fn build_subsystems(
    molecule: &Molecule,
    basis: &Basis,
    cores: &[Vec<usize>],
    buffer_radius: f64,
) -> Vec<Subsystem> {
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let r2 = buffer_radius * buffer_radius;

    // Under a cell, "how far apart" means the **minimum image** distance, not the difference of
    // the stored coordinates.
    //
    // This is what makes divide-and-conquer periodic rather than merely tolerant of a cell. A
    // subsystem near the cell boundary has neighbours on the other side of it, and measuring by
    // raw coordinates puts them at the far end of the cell instead — so the buffer misses them
    // and the truncation keeps blocks it should drop.
    //
    // The symptom is not a wrong-looking energy. Both the convergence-with-buffer test and the
    // Yang sum rule stay satisfied, because they only need the two uses of the distance to agree
    // with *each other*. What breaks is size consistency: measured before this, a doubled cell
    // cost 1.6e-4 eV more than twice the primitive cell, because the two describe the same
    // infinite crystal but disagree about which neighbours are within the buffer.
    let distance2 = |a: Vec3, b: Vec3| -> f64 {
        match molecule.cell {
            Some(cell) => cell.minimum_image(b - a).norm2(),
            None => (b - a).norm2(),
        }
    };

    cores
        .par_iter()
        .map(|core| {
            let mut in_core = vec![false; positions.len()];
            for &c in core {
                in_core[c] = true;
            }
            let mut atoms: Vec<usize> = (0..positions.len())
                .filter(|&j| {
                    in_core[j]
                        || core
                            .iter()
                            .any(|&c| distance2(positions[c], positions[j]) <= r2)
                })
                .collect();
            atoms.sort_unstable();

            let core_flag: Vec<bool> = atoms.iter().map(|&a| in_core[a]).collect();

            let mut aos = Vec::new();
            let mut ao_core_flag = Vec::new();
            for (local, &a) in atoms.iter().enumerate() {
                for k in 0..basis.atom_norb[a] {
                    aos.push(basis.atom_offset[a] + k);
                    ao_core_flag.push(core_flag[local]);
                }
            }

            // Yang weight per atom-pair block, already truncated at the buffer radius. See the
            // type documentation: the truncation is what makes the weights sum to exactly one.
            let n = atoms.len();
            let mut weight = vec![vec![0.0; n]; n];
            for p in 0..n {
                for q in 0..n {
                    let w = 0.5 * (f64::from(core_flag[p]) + f64::from(core_flag[q]));
                    if w > 0.0 && distance2(positions[atoms[p]], positions[atoms[q]]) <= r2 {
                        weight[p][q] = w;
                    }
                }
            }

            Subsystem {
                core_atoms: core.clone(),
                atoms,
                aos,
                ao_core_flag,
                weight,
            }
        })
        .collect()
}

/// Total Yang weight applied to each atom-pair block, summed over subsystems.
///
/// Exposed so the sum rule can be checked **directly** rather than inferred from the energy
/// agreeing with a full SCF. Those are different claims: an energy can agree because the errors
/// cancel, whereas this is the identity the method rests on. Entry `(a, b)` must be exactly 1
/// when `|R_a − R_b| ≤ buffer_radius` and exactly 0 otherwise.
pub fn partition_weight_sum(molecule: &Molecule, subsystems: &[Subsystem]) -> Matrix {
    let nat = molecule.atoms.len();
    let mut total = Matrix::zeros(nat, nat);
    for sub in subsystems {
        for (p, &a) in sub.atoms.iter().enumerate() {
            for (q, &b) in sub.atoms.iter().enumerate() {
                total[(a, b)] += sub.weight[p][q];
            }
        }
    }
    total
}

/// Divide-and-conquer SCF.
///
/// `options` supplies charge, multiplicity and reference exactly as for [`crate::run_am1`];
/// `dc` supplies the partitioning. Returns the assembled global density and the energy
/// evaluated from it with the ordinary (undivided) energy expression, so that a buffer large
/// enough to cover the whole system reproduces the full SCF to roundoff.
pub fn run_divide_conquer(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
    dc: &DcOptions,
) -> Result<DcResult> {
    run_on_subsystems(molecule, params, options, dc, None)
}

/// The subsystems [`run_divide_conquer`] uses for this geometry.
fn subsystems_of(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
    dc: &DcOptions,
) -> Result<Vec<Subsystem>> {
    let molecule = &options.prepared(molecule)?.0;
    let basis = Basis::build(molecule, params)?;
    let _t = crate::timing::Timer::start("dc:subsystems");
    let cores = partition_atoms(molecule, dc.core_size);
    Ok(build_subsystems(molecule, &basis, &cores, dc.buffer_radius))
}

/// [`run_divide_conquer`], on subsystems settled beforehand when `fixed` is given.
fn run_on_subsystems(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
    dc: &DcOptions,
    fixed: Option<&[Subsystem]>,
) -> Result<DcResult> {
    dc.validate()?;
    let prepared = options.prepared(molecule)?;
    let (molecule, options) = (&prepared.0, &prepared.1);
    crate::linalg::enable_parallelism();
    let nat = molecule.atoms.len();
    if nat == 0 {
        return Err(Am1Error::InvalidInput("empty molecule".into()));
    }

    let basis = Basis::build(molecule, params)?;
    let _tcore = crate::timing::Timer::start("dc:core");
    let neighbors =
        NeighborList::build_screened(molecule, options.realspace_cutoff, options.multipole_cutoff);
    let core =
        build_core_with_neighbors(molecule, &basis, params, &neighbors, options.core_build())?;

    drop(_tcore);
    let built;
    let subsystems = match fixed {
        Some(s) => s,
        None => {
            built = subsystems_of(molecule, params, options, dc)?;
            &built
        }
    };

    // The electrons are counted as the full SCF counts them, so a charged or open-shell system
    // takes the same route here as there.
    let ElectronCount {
        charge,
        multiplicity,
        n_alpha,
        n_beta,
    } = count_electrons(
        molecule,
        params,
        basis.nao,
        options.charge,
        options.multiplicity,
    )?;
    let unrestricted = match options.reference {
        ScfReference::Auto => n_alpha != n_beta,
        ScfReference::Unrestricted => true,
        ScfReference::Restricted if n_alpha != n_beta => {
            return Err(Am1Error::InvalidInput(format!(
                "restricted (RHF) reference requires a closed shell, but multiplicity \
                 {multiplicity} gives {n_alpha} alpha and {n_beta} beta electrons; use the unrestricted \
                 (UHF) reference for open-shell systems"
            )));
        }
        ScfReference::Restricted => false,
    };

    let divided = Divided {
        molecule,
        basis: &basis,
        params,
        core: &core,
        subsystems,
        electrons: if unrestricted {
            vec![n_alpha as f64, n_beta as f64]
        } else {
            vec![(n_alpha + n_beta) as f64]
        },
        capacity: if unrestricted { 1.0 } else { 2.0 },
        dc,
        pattern: retained_pattern(&basis, subsystems, basis.nao),
    };
    let state = divided.solve(options)?;

    let core_ev = crate::repulsion::core_core_energy_with_neighbors(molecule, params, &neighbors)?;
    // The external field's nuclear half, as `run_am1` does it. The electronic half is already in
    // `state.electronic_ev`, having entered through `H_core`.
    let field_nuclear_ev = match options.electric_field {
        Some(f) => crate::dipole::field_core_energy(molecule, params, f)?,
        None => 0.0,
    };
    let total_ev = state.electronic_ev + core_ev + field_nuclear_ev;

    let mut e_isol_sum = 0.0;
    let mut eheat_sum = 0.0;
    for atom in &molecule.atoms {
        let e = params.element(atom.z)?;
        e_isol_sum += e.e_isol;
        eheat_sum += e.eheat_ev;
    }
    let heat_of_formation_kcal = (total_ev - e_isol_sum + eheat_sum) * crate::constants::EV_TO_KCAL;

    let mut charges = vec![0.0; nat];
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let mut pop = 0.0;
        for mu in 0..n {
            pop += state.density[(off + mu, off + mu)];
        }
        charges[ia] = params.element(atom.z)?.core_charge - pop;
    }
    let placed: f64 = charges.iter().sum();
    if (placed - charge).abs().is_nan() || (placed - charge).abs() > 1.0e-6 * nat as f64 {
        return Err(Am1Error::InvalidInput(format!(
            "the subsystems hold a total charge of {placed} instead of {charge}"
        )));
    }

    let small_gap_warning = if state.partial {
        Some(
            "a level at the chemical potential is partly occupied: the result describes an \
             ensemble of states at the electronic temperature, not one state. A larger buffer \
             does not change that; a lower smearing or another multiplicity may."
                .to_string(),
        )
    } else {
        (state.gap_ev < dc.gap_warn_ev).then(|| {
            format!(
            "smallest subsystem gap is {:.3} eV, below the {:.3} eV threshold. Divide-and-conquer \
             assumes the density matrix decays with distance, which is a property of gapped \
             systems; in a small-gap or metallic system it decays algebraically, so the buffer \
             radius would have to grow with the system and neither the accuracy nor the linear \
             scaling holds. Check the result against a full SCF, or increase buffer_radius.",
            state.gap_ev, dc.gap_warn_ev
        )
        })
    };

    let diagonalization_work: f64 = subsystems
        .iter()
        .map(|s| {
            let n = s.nao() as f64;
            n * n * n
        })
        .sum();
    let largest_subsystem_aos = subsystems.iter().map(|s| s.nao()).max().unwrap_or(0);
    let retained_density_blocks = count_retained_blocks(&basis, &state.density, nat);
    let diis_pattern_elements = divided.pattern.len();
    let dense_triangle_elements = basis.nao * (basis.nao + 1) / 2;

    // No `timing::report` here — see the note in `crate::timing` and in `run_am1`.

    Ok(DcResult {
        density: state.density,
        spin_density: state.spin_density,
        charges,
        electronic_ev: state.electronic_ev,
        core_ev,
        total_ev,
        heat_of_formation_kcal,
        fermi_energy_ev: state.fermi_energies[0],
        fermi_energies_ev: state.fermi_energies,
        entropy_ev: state.entropy_ev,
        converged: state.converged,
        residual: state.residual,
        iterations: state.iterations,
        unrestricted,
        homo_lumo_gap_ev: state.gap_ev,
        small_gap_warning,
        charged_cell_warning: molecule.cell.and_then(|c| {
            crate::pbc::scf::charged_cell_warning(options.charge, c.n_periodic(), options.ewald)
        }),
        subsystems: subsystems.len(),
        largest_subsystem_aos,
        diagonalization_work,
        coulomb_work: core.pairs.len(),
        exchange_work: state.exchange_work,
        retained_density_blocks,
        diis_pattern_elements,
        dense_triangle_elements,
    })
}

#[derive(Clone)]
struct DcState {
    /// One per channel: the total, or α and β.
    channels: Vec<Matrix>,
    density: Matrix,
    spin_density: Option<Matrix>,
    electronic_ev: f64,
    fermi_energies: Vec<f64>,
    entropy_ev: f64,
    gap_ev: f64,
    /// Whether a level that matters is neither full nor empty.
    partial: bool,
    converged: bool,
    residual: f64,
    iterations: usize,
    exchange_work: usize,
}

/// Diagonalize every subsystem's block of `f` and return `(eigenvalues, eigenvectors)` per
/// subsystem, together with the core projection `n^α_i` of each level.
fn solve_subsystems(f: &Matrix, subsystems: &[Subsystem]) -> Result<Vec<SubSolution>> {
    let _t = crate::timing::Timer::start("dc:diagonalize");
    subsystems
        .par_iter()
        .map(|sub| {
            let n = sub.nao();
            let mut block = Matrix::zeros(n, n);
            for (p, &mu) in sub.aos.iter().enumerate() {
                for (q, &nu) in sub.aos.iter().enumerate() {
                    block[(p, q)] = f[(mu, nu)];
                }
            }
            let (eps, c) = symmetric_eigen(&block)?;
            // n^α_i = Σ_{μ ∈ core α} |c_{μi}|². No S: the NDDO AO basis is orthonormal, which is
            // exactly the simplification that makes the projection a plain column sum.
            let projection: Vec<f64> = (0..n)
                .map(|i| {
                    (0..n)
                        .filter(|&p| sub.ao_core_flag[p])
                        .map(|p| c[(p, i)] * c[(p, i)])
                        .sum()
                })
                .collect();
            Ok(SubSolution {
                energies: eps,
                coeff: c,
                projection,
            })
        })
        .collect()
}

struct SubSolution {
    energies: Vec<f64>,
    coeff: Matrix,
    projection: Vec<f64>,
}

/// Fill every subsystem level of every subsystem against one chemical potential.
///
/// `capacity` is 2 for a restricted run (a spatial orbital holds two electrons) and 1 for one
/// spin channel.
fn common_fermi(
    solutions: &[SubSolution],
    capacity: f64,
    electrons: f64,
    filling: Filling,
) -> Result<(Vec<Vec<f64>>, f64, f64)> {
    let mut levels = Vec::new();
    for sol in solutions {
        for (i, &e) in sol.energies.iter().enumerate() {
            levels.push(Level {
                energy: e,
                weight: capacity * sol.projection[i],
            });
        }
    }
    let occ = fill(&levels, electrons, filling)?;

    // Unflatten back into per-subsystem occupation fractions.
    let mut out = Vec::with_capacity(solutions.len());
    let mut cursor = 0;
    for sol in solutions {
        let n = sol.energies.len();
        out.push(occ.fractions[cursor..cursor + n].to_vec());
        cursor += n;
    }
    Ok((out, occ.fermi_energy, occ.ts))
}

/// A level counts towards the gap once the ones up to it, counted from the chemical potential,
/// have this much of themselves on the core.
const CORE_SHARE: f64 = 0.05;

/// Smallest gap straddling `mu` across all subsystems, as their cores see it.
///
/// Cutting a bond at the edge of a buffer leaves a level in the middle of the gap with next to
/// nothing on the core, and it plays no part in the density; so levels enter by their core share.
fn smallest_gap(solutions: &[SubSolution], mu: f64) -> f64 {
    let mut gap = f64::INFINITY;
    for sol in solutions {
        let split = sol.energies.partition_point(|&e| e <= mu);
        let first_real = |levels: &[usize]| {
            let mut share = 0.0;
            let found = levels.iter().find(|&&i| {
                share += sol.projection[i];
                share >= CORE_SHARE
            });
            found.map(|&i| sol.energies[i])
        };
        let below: Vec<usize> = (0..split).rev().collect();
        let above: Vec<usize> = (split..sol.energies.len()).collect();
        if let (Some(below), Some(above)) = (first_real(&below), first_real(&above)) {
            gap = gap.min(above - below);
        }
    }
    gap
}

/// Whether some level holds a share of the core and is neither full nor empty.
fn partly_filled(solutions: &[SubSolution], fractions: &[Vec<f64>]) -> bool {
    solutions.iter().zip(fractions).any(|(sol, frac)| {
        frac.iter()
            .zip(&sol.projection)
            .any(|(f, share)| f.min(1.0 - f) * share > 0.5 * CORE_SHARE)
    })
}

/// Assemble the global density from the subsystem solutions and the Yang weights.
fn assemble_density(
    nao: usize,
    basis: &Basis,
    subsystems: &[Subsystem],
    solutions: &[SubSolution],
    fractions: &[Vec<f64>],
    capacity: f64,
) -> Matrix {
    let _t = crate::timing::Timer::start("dc:assemble");

    // Per subsystem: D^α = Σ_i (capacity · f_i) c_i c_iᵀ, formed as one matrix product over the
    // occupied columns rather than an outer-product loop, then scattered with the Yang weights.
    let blocks: Vec<Matrix> = subsystems
        .par_iter()
        .zip(solutions.par_iter())
        .zip(fractions.par_iter())
        .map(|((sub, sol), frac)| {
            let n = sub.nao();
            let kept: Vec<usize> = (0..n).filter(|&i| frac[i] > 1.0e-14).collect();
            let mut scaled = Matrix::zeros(n, kept.len());
            for (col, &i) in kept.iter().enumerate() {
                let s = (capacity * frac[i]).sqrt();
                for p in 0..n {
                    scaled[(p, col)] = sol.coeff[(p, i)] * s;
                }
            }
            // Sequential and transpose-free: this closure is already a rayon task per
            // subsystem, and faer's own threads would contend with that outer pool.
            scaled.matmul_transpose_seq(&scaled)
        })
        .collect();

    let mut p = Matrix::zeros(nao, nao);
    for (sub, block) in subsystems.iter().zip(&blocks) {
        // AO offsets of each subsystem atom inside the subsystem's own indexing.
        let mut local_off = Vec::with_capacity(sub.atoms.len());
        let mut acc = 0;
        for &a in &sub.atoms {
            local_off.push(acc);
            acc += basis.atom_norb[a];
        }
        for (pa, &a) in sub.atoms.iter().enumerate() {
            for (qb, &b) in sub.atoms.iter().enumerate() {
                let w = sub.weight[pa][qb];
                if w == 0.0 {
                    continue;
                }
                let (ga, gb) = (basis.atom_offset[a], basis.atom_offset[b]);
                let (la, lb) = (local_off[pa], local_off[qb]);
                for i in 0..basis.atom_norb[a] {
                    for j in 0..basis.atom_norb[b] {
                        p[(ga + i, gb + j)] += w * block[(la + i, lb + j)];
                    }
                }
            }
        }
    }
    p
}

fn count_retained_blocks(basis: &Basis, p: &Matrix, nat: usize) -> usize {
    let mut count = 0;
    for a in 0..nat {
        for b in 0..nat {
            let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
            let mut nonzero = false;
            'outer: for i in 0..basis.atom_norb[a] {
                for j in 0..basis.atom_norb[b] {
                    if p[(oa + i, ob + j)] != 0.0 {
                        nonzero = true;
                        break 'outer;
                    }
                }
            }
            if nonzero {
                count += 1;
            }
        }
    }
    count
}

/// Number of pairs whose same-spin density block survives, i.e. the exchange work per Fock
/// build. Counted here rather than inside the Fock build so that the Fock build stays a pure
/// function of its arguments.
fn count_exchange_work(core: &CoreHamiltonian, basis: &Basis, p_spin: &Matrix) -> usize {
    core.pairs
        .iter()
        .filter(|pair| {
            let (oa, ob) = (basis.atom_offset[pair.a], basis.atom_offset[pair.b]);
            let (na, nb) = (pair.te.norb_i, pair.te.norb_j);
            (0..na).any(|i| (0..nb).any(|j| p_spin[(oa + i, ob + j)] != 0.0))
        })
        .count()
}

/// Pulay DIIS on the density residual `r = P_out − P_in`.
///
/// Not the `[F, P]` commutator the full SCF uses: the divide-and-conquer density is assembled
/// from separately-diagonalized blocks, so it does not commute with the global Fock matrix even
/// at convergence and that residual would never reach zero. The density residual does.
/// The history is stored as **packed upper triangles**, and the depth is capped by a memory
/// budget rather than fixed.
///
/// Both matter at the sizes this method exists for. A depth-8 history of full `nao × nao`
/// densities and residuals is 16 dense matrices; at 1536 atoms (3072 AOs) that is 1.2 GB, which
/// is most of the peak footprint of the whole calculation and is quadratic in the atom count —
/// exactly the wrong shape for the one part of the code whose purpose is large systems.
///
/// Packing halves it exactly. The divide-and-conquer density is symmetric (the Yang weight
/// `½(d_μ + d_ν)` is symmetric and every subsystem block is), so is the residual as a difference
/// of two symmetric matrices, so nothing is approximated by storing one triangle. The cap
/// handles the rest: below the budget the depth is the full 8, and above it the history is
/// shortened rather than the calculation failing.
struct DensityDiis {
    /// History entries, gathered onto [`DensityDiis::pattern`].
    inputs: Vec<Vec<f64>>,
    residuals: Vec<Vec<f64>>,
    /// Flat row-major indices `row·nao + col`, `row ≤ col`, of the elements the divide-and-conquer
    /// density can be nonzero at — sorted, deduplicated, built once from the subsystem weights.
    ///
    /// This is what makes the history `O(N)` rather than `O(N²)`. The density is truncated at the
    /// buffer radius *exactly* — [`assemble_density`] never writes a block whose Yang weight is
    /// zero — so every element outside this set is identically zero at every iteration, and
    /// storing it was storing zeros. At 1029 atoms with a 12 Bohr buffer the dense packed triangle
    /// is 2.1 M elements and the pattern is about 0.2 M, and the gap widens linearly with the
    /// system: the pattern grows as `N · (atoms within the buffer)` while the triangle grows as
    /// `N²`.
    pattern: Vec<usize>,
    /// `2` for an off-diagonal element, `1` for a diagonal one — the multiplicity each entry
    /// stands for in the full symmetric matrix.
    multiplicity: Vec<f64>,
    /// `dots[i][j] = ⟨r_i, r_j⟩` for `j ≤ i` — the lower triangle of the DIIS B matrix, kept
    /// between iterations.
    ///
    /// These never change once computed: an entry depends only on two residuals that are already
    /// in the history, and a residual is never modified after it is pushed. Rebuilding the whole
    /// matrix every iteration was the largest single cost in a large run — see `push`.
    dots: Vec<Vec<f64>>,
    nao: usize,
    /// Channels stored one after another in each entry. They share one set of coefficients: the
    /// two spins of an unrestricted run are one problem, and extrapolating them apart lets them
    /// chase each other.
    channels: usize,
    max: usize,
}

/// The AO index pairs the divide-and-conquer density can be nonzero at, as flat `row·nao + col`
/// indices with `row ≤ col`.
///
/// Read off the subsystem Yang weights, which are the same thing [`assemble_density`] consults
/// before writing a block — so this is the density's actual sparsity pattern rather than a
/// distance criterion that happens to agree with it.
fn retained_pattern(basis: &Basis, subsystems: &[Subsystem], nao: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for sub in subsystems {
        for (pa, &a) in sub.atoms.iter().enumerate() {
            for (qb, &b) in sub.atoms.iter().enumerate() {
                if sub.weight[pa][qb] == 0.0 {
                    continue;
                }
                let (ga, gb) = (basis.atom_offset[a], basis.atom_offset[b]);
                for i in 0..basis.atom_norb[a] {
                    for j in 0..basis.atom_norb[b] {
                        let (r, c) = (ga + i, gb + j);
                        let (r, c) = if r <= c { (r, c) } else { (c, r) };
                        out.push(r * nao + c);
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Memory the DIIS history is allowed, in bytes. 512 MB is generous for a workstation and still
/// bounds the depth at the sizes where the quadratic growth would otherwise dominate.
const DIIS_MEMORY_BUDGET: usize = 512 << 20;

impl DensityDiis {
    /// Gather a symmetric matrix onto the retained pattern.
    ///
    /// A gather rather than the contiguous row copies the dense version used: the pattern is
    /// sorted, so this still walks `m` forwards, but it touches only the elements that can be
    /// nonzero. That is the whole saving — a tenth of the memory traffic at 1029 atoms, and a
    /// falling fraction as the system grows.
    fn gather(&self, ms: &[Matrix]) -> Vec<f64> {
        ms.iter()
            .flat_map(|m| {
                debug_assert_eq!((m.rows, m.cols), (self.nao, self.nao));
                let src = m.as_slice();
                self.pattern.iter().map(|&k| src[k])
            })
            .collect()
    }

    fn new(max: usize, nao: usize, pattern: Vec<usize>, channels: usize) -> Self {
        // Two arrays (input and residual) per history entry.
        let per_entry = 2 * channels * pattern.len().max(1) * std::mem::size_of::<f64>();
        let affordable = (DIIS_MEMORY_BUDGET / per_entry.max(1)).max(2);
        let weights = pattern
            .iter()
            .map(|&k| if k / nao == k % nao { 1.0 } else { 2.0 });
        let multiplicity = (0..channels).flat_map(|_| weights.clone()).collect();
        Self {
            inputs: Vec::new(),
            residuals: Vec::new(),
            dots: Vec::new(),
            pattern,
            multiplicity,
            nao,
            channels,
            max: max.min(affordable),
        }
    }

    fn push(&mut self, input: &[Matrix], output: &[Matrix]) {
        let (i_packed, mut r_packed) = (self.gather(input), self.gather(output));
        for (r, i) in r_packed.iter_mut().zip(&i_packed) {
            *r -= i;
        }
        self.inputs.push(i_packed);
        self.residuals.push(r_packed);

        // Only the new residual's row of the B matrix is new; every other entry is already known.
        //
        // This is why the cache exists. `extrapolate` used to call `residual_dot` for all `n²`
        // ordered pairs — both triangles — on every iteration. At 1029 atoms a packed residual is
        // 16.9 MB, so a depth-8 history meant 64 dot products over 2 × 16.9 MB: 2.2 GB of memory
        // traffic per SCF iteration, none of which fits in any cache. It was invisible because it
        // sat *between* the phase timers rather than inside one, which is why the labelled phases
        // summed to 8.8 s of a 16.1 s run.
        //
        // One row instead of the full matrix turns 64 dot products per iteration into at most 8.
        //
        // In parallel, because the entries are independent and each streams two 16.9 MB arrays:
        // the loop is memory-bound, and several cores pull more bandwidth than one.
        let i = self.residuals.len() - 1;
        let row: Vec<f64> = {
            let this: &Self = self;
            (0..=i)
                .into_par_iter()
                .map(|j| this.residual_dot(i, j))
                .collect()
        };
        self.dots.push(row);

        if self.inputs.len() > self.max {
            self.inputs.remove(0);
            self.residuals.remove(0);
            // The evicted residual has to leave both axes of the cache, not just one.
            self.dots.remove(0);
            for row in &mut self.dots {
                row.remove(0);
            }
        }
    }

    /// `⟨rᵢ, rⱼ⟩` over the full matrices, from the gathered triangles.
    ///
    /// Each stored element stands for one or two elements of the symmetric matrix, so it is
    /// weighted by its multiplicity. A flat three-way `zip` over contiguous memory, which
    /// vectorizes; the summation order differs from a walk over the full matrix, so the last bit
    /// can move, which is far below anything asserted anywhere.
    fn residual_dot(&self, i: usize, j: usize) -> f64 {
        let (a, b) = (&self.residuals[i], &self.residuals[j]);
        a.iter()
            .zip(b.iter())
            .zip(&self.multiplicity)
            .map(|((x, y), w)| w * x * y)
            .sum()
    }

    fn extrapolate(&self) -> Option<Vec<Matrix>> {
        let n = self.inputs.len();
        if n < 2 {
            return None;
        }
        let dim = n + 1;
        let mut b = Matrix::zeros(dim, dim);
        // Normalize by the largest entry: the residuals span many orders of magnitude over an
        // SCF, and an unscaled B matrix becomes numerically singular long before the history is
        // actually redundant.
        let mut scale = 0.0_f64;
        for i in 0..n {
            // Read from the cache `push` filled in, and mirror: the B matrix is a Gram matrix, so
            // the upper triangle is the lower one transposed and there is nothing to recompute.
            for j in 0..=i {
                let v = self.dots[i][j];
                b[(i, j)] = v;
                b[(j, i)] = v;
                scale = scale.max(v.abs());
            }
            b[(i, n)] = -1.0;
            b[(n, i)] = -1.0;
        }
        if scale <= 0.0 {
            return None;
        }
        for i in 0..n {
            for j in 0..n {
                b[(i, j)] /= scale;
            }
            // Tikhonov ridge, for the same reason.
            b[(i, i)] += 1.0e-10;
        }
        let mut rhs = vec![0.0; dim];
        rhs[n] = -1.0;
        let coeff = crate::linalg::solve_linear(&b, &rhs).ok()?;
        if coeff.iter().take(n).any(|c| !c.is_finite()) {
            return None;
        }

        // Accumulate the combination in gathered form, then scatter once.
        //
        // The obvious loop writes `out[(row, col)]` and `out[(col, row)]` for every history entry,
        // so a depth-8 history makes eight scattered passes over an `nao × nao` matrix. Summing
        // the gathered triangles first is eight flat passes over the pattern and exactly one
        // scatter.
        //
        // Everything outside the pattern stays zero, which is not an approximation: the
        // divide-and-conquer density is identically zero there at every iteration, so any linear
        // combination of history entries is too.
        let mut packed = vec![0.0; self.channels * self.pattern.len()];
        for (i, c) in coeff.iter().take(n).enumerate() {
            let (src, res) = (&self.inputs[i], &self.residuals[i]);
            for ((p, s), r) in packed.iter_mut().zip(src).zip(res) {
                *p += c * (s + r);
            }
        }
        let nao = self.nao;
        let scatter = |packed: &[f64]| {
            let mut out = Matrix::zeros(nao, nao);
            let dst = out.as_mut_slice();
            for (&k, v) in self.pattern.iter().zip(packed) {
                let (row, col) = (k / nao, k % nao);
                dst[k] = *v;
                dst[col * nao + row] = *v;
            }
            out
        };
        Some(packed.chunks(self.pattern.len()).map(scatter).collect())
    }
}

fn rms_diff(a: &Matrix, b: &Matrix) -> f64 {
    let n = a.as_slice().len().max(1);
    (a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        / n as f64)
        .sqrt()
}

/// States closer than this (eV) are the same one found again.
const SAME_STATE: f64 = 1.0e-4;
/// Starts from scrambled densities.
const SCRAMBLED_STARTS: u64 = 2;
/// Electron moves tried in each channel: from the two highest occupied to the two lowest empty
/// levels.
const MOVES: usize = 4;
const MAX_MOVED_STARTS: usize = 24;
/// Up to this many orbitals the full SCF is asked for the state.
const SMALL_SYSTEM: usize = 160;

/// The divide-and-conquer problem: everything that does not change from pass to pass.
struct Divided<'a> {
    molecule: &'a Molecule,
    basis: &'a Basis,
    params: &'a Am1Parameters,
    core: &'a CoreHamiltonian,
    subsystems: &'a [Subsystem],
    /// Electrons per channel: the total, or α and β.
    electrons: Vec<f64>,
    /// Electrons one level holds.
    capacity: f64,
    dc: &'a DcOptions,
    pattern: Vec<usize>,
}

/// How a run mixes its densities.
#[derive(Clone, Copy, PartialEq)]
enum Mixing {
    /// DIIS, with linear mixing until it has a history.
    Diis,
    /// Linear mixing alone, for what DIIS does not settle.
    Damped(f64),
}

impl Divided<'_> {
    /// Find a self-consistent density.
    ///
    /// The same search as the full SCF makes, for the same reason: an open shell, or a small gap,
    /// has more than one solution, and the symmetric atomic guess leads to the one with the
    /// degenerate levels shared out, which is electronvolts too high.
    ///
    /// When every subsystem holds the whole system the full SCF has already solved the problem, so
    /// its state is where this starts. So it is for a small system with several solutions, where the
    /// full SCF costs little and searches more thoroughly than this can afford to.
    fn solve(&self, options: &Am1Options) -> Result<DcState> {
        let guess = self.guess()?;
        // A handful of iterations is a caller asking what a handful of iterations gives.
        let patient = self.dc.max_scf >= 25;
        if patient && self.is_whole() {
            if let Some(found) = self.full_scf_state(options)? {
                return Ok(found);
            }
        }
        let mut best = self.settle(guess.clone(), patient)?;
        let open = self.electrons.len() == 2 && self.electrons[0] != self.electrons[1];
        let ambiguous =
            open || !best.converged || best.partial || best.gap_ev < crate::scf_engine::SEARCH_GAP;
        if !(self.dc.search_states && patient && ambiguous) {
            return Ok(best);
        }
        if self.basis.nao <= SMALL_SYSTEM && !self.is_whole() {
            if let Some(found) = self.full_scf_state(options)? {
                return Ok(found);
            }
        }
        // From here on a start that does not settle by itself is given up, unless nothing has yet.
        let lower = |s: &DcState, best: &DcState| {
            s.converged && (!best.converged || s.free_energy() < best.free_energy() - SAME_STATE)
        };
        for seed in 0..SCRAMBLED_STARTS {
            let start = if seed % 2 == 0 {
                self.scrambled(&guess, seed, 1.0)
            } else {
                self.scrambled(&best.channels, seed, 0.3)
            };
            let next = self.settle(start, !best.converged)?;
            if lower(&next, &best) {
                best = next;
            }
        }
        // Levels shared out by the smearing are often a state in which nothing has decided between
        // them. So decide first, and smear afterwards.
        if self.dc.filling != Filling::Aufbau && (best.partial || !best.converged) {
            let sharp = DcOptions {
                filling: Filling::Aufbau,
                ..self.dc.clone()
            };
            for seed in 0..SCRAMBLED_STARTS {
                let sharp = Divided {
                    dc: &sharp,
                    pattern: self.pattern.clone(),
                    electrons: self.electrons.clone(),
                    ..*self
                };
                let decided =
                    sharp.settle(self.scrambled(&best.channels, seed, 1.0), !best.converged)?;
                let next = self.settle(decided.channels, !best.converged)?;
                if lower(&next, &best) {
                    best = next;
                }
            }
        }
        // Then one electron moved at a time, until that leads no lower.
        let (mut k, mut starts) = (0, 0);
        while k < MOVES * self.electrons.len() && starts < MAX_MOVED_STARTS && best.converged {
            let (channel, step) = (k % self.electrons.len(), k / self.electrons.len());
            k += 1;
            if let Some(start) = self.excited(&best, channel, [step / 2, step % 2])? {
                starts += 1;
                let next = self.settle(start, !best.converged)?;
                if lower(&next, &best) {
                    (best, k) = (next, 0);
                }
            }
        }
        Ok(best)
    }

    /// The densities of `s` with an electron of `channel` moved from the occupied level `from` to
    /// the empty level `to`, both counted from the gap and over all subsystems. `None` if there is
    /// no such level.
    fn excited(
        &self,
        s: &DcState,
        channel: usize,
        [from, to]: [usize; 2],
    ) -> Result<Option<Vec<Matrix>>> {
        let nao = self.basis.nao;
        let fock = self.fock(&s.channels)?;
        let solutions = solve_subsystems(&fock[channel], self.subsystems)?;
        let mu = s.fermi_energies[channel];
        // A level shows up in every subsystem that it reaches; the one that owns it counts.
        let mut levels: Vec<(f64, usize, usize)> = Vec::new();
        for (a, sol) in solutions.iter().enumerate() {
            for (i, &e) in sol.energies.iter().enumerate() {
                if sol.projection[i] > 0.4 {
                    levels.push((e, a, i));
                }
            }
        }
        levels.sort_by(|x, y| x.0.total_cmp(&y.0));
        let split = levels.partition_point(|l| l.0 <= mu);
        let (Some(from), Some(to)) = (
            split.checked_sub(from + 1).map(|k| levels[k]),
            levels.get(split + to).copied(),
        ) else {
            return Ok(None);
        };
        let mut orbitals = [vec![0.0; nao], vec![0.0; nao]];
        for (full, (_, a, i)) in orbitals.iter_mut().zip([from, to]) {
            for (row, &mu) in self.subsystems[a].aos.iter().enumerate() {
                full[mu] = solutions[a].coeff[(row, i)];
            }
        }
        let mut out = s.channels.clone();
        for &k in &self.pattern {
            let (i, j) = (k / nao, k % nao);
            let change = orbitals[1][i] * orbitals[1][j] - orbitals[0][i] * orbitals[0][j];
            let new = out[channel][(i, j)] + self.capacity * change;
            out[channel][(i, j)] = new;
            out[channel][(j, i)] = new;
        }
        Ok(Some(out))
    }

    /// The state that the one of the full SCF leads to.
    fn full_scf_state(&self, options: &Am1Options) -> Result<Option<DcState>> {
        let controls = Am1Options {
            max_scf: options.max_scf.max(self.dc.max_scf),
            ..options.clone()
        };
        let occupied = self
            .electrons
            .iter()
            .map(|n| (n / self.capacity).round() as usize);
        let full = crate::scf::ground_state(
            self.molecule,
            self.basis,
            self.params,
            self.core,
            occupied.collect(),
            &controls,
        );
        let Ok(full) = full else { return Ok(None) };
        let at = self.settle(self.kept(full), true)?;
        Ok(at.converged.then_some(at))
    }

    /// `densities` without the blocks that divide and conquer leaves out.
    fn kept(&self, mut densities: Vec<Matrix>) -> Vec<Matrix> {
        let nao = self.basis.nao;
        for m in &mut densities {
            let mut kept = Matrix::zeros(nao, nao);
            for &k in &self.pattern {
                let (i, j) = (k / nao, k % nao);
                kept[(i, j)] = m[(i, j)];
                kept[(j, i)] = m[(j, i)];
            }
            *m = kept;
        }
        densities
    }

    /// Whether every subsystem is the whole system, with nothing truncated.
    fn is_whole(&self) -> bool {
        let nao = self.basis.nao;
        self.pattern.len() == nao * (nao + 1) / 2 && self.subsystems.iter().all(|s| s.nao() == nao)
    }

    /// A fixed perturbation of `densities`, on the blocks that are kept.
    fn scrambled(&self, densities: &[Matrix], seed: u64, amplitude: f64) -> Vec<Matrix> {
        let scrambler = crate::scramble::Scrambler::new(self.molecule, self.basis);
        self.kept(scrambler.scrambled(densities, seed, amplitude))
    }

    /// Superposition of atomic densities, split between the channels in proportion to their
    /// electrons.
    fn guess(&self) -> Result<Vec<Matrix>> {
        let total = crate::scf::sad_density(self.molecule, self.basis, self.params)?;
        let all: f64 = self.electrons.iter().sum::<f64>().max(1.0);
        Ok(self
            .electrons
            .iter()
            .map(|n| {
                let mut p = total.clone();
                for v in p.as_mut_slice() {
                    *v *= n / all;
                }
                p
            })
            .collect())
    }

    /// Fock matrices of the channels.
    fn fock(&self, p: &[Matrix]) -> Result<Vec<Matrix>> {
        let _t = crate::timing::Timer::start("dc:fock");
        let (m, b, par, c) = (self.molecule, self.basis, self.params, self.core);
        match p {
            [total] => Ok(vec![crate::fock::build_fock(m, b, par, c, total)?]),
            _ => {
                let total = combined(&p[0], &p[1], 1.0);
                p.iter()
                    .map(|spin| crate::fock::build_fock_spin(m, b, par, c, &total, spin))
                    .collect()
            }
        }
    }

    fn electronic_energy(&self, p: &[Matrix], f: &[Matrix]) -> f64 {
        let _t = crate::timing::Timer::start("dc:energy");
        p.iter()
            .zip(f)
            .map(|(p, f)| 0.5 * (p.frobenius_dot(&self.core.h_core) + p.frobenius_dot(f)))
            .sum()
    }

    /// Iterate from `start`, and once more without extrapolation if that does not settle.
    fn settle(&self, start: Vec<Matrix>, patient: bool) -> Result<DcState> {
        let first = self.run(start, Mixing::Diis)?;
        if first.converged || !patient {
            return Ok(first);
        }
        for step in [0.2, 0.05] {
            let next = self.run(first.channels.clone(), Mixing::Damped(step))?;
            if next.converged {
                return Ok(next);
            }
        }
        Ok(first)
    }

    fn run(&self, mut p: Vec<Matrix>, mixing: Mixing) -> Result<DcState> {
        let nao = self.basis.nao;
        let channels = p.len();
        let mut diis = DensityDiis::new(8, nao, self.pattern.clone(), channels);
        let mut e_old = 0.0;
        let mut converged = false;
        let mut iterations = 0;
        let mut fermi = vec![0.0; channels];
        let mut entropy = 0.0;
        let mut gap = 0.0;
        let mut partial = false;
        let mut residual = f64::INFINITY;

        for iter in 0..self.dc.max_scf {
            crate::interrupt::check()?;
            iterations = iter + 1;
            let f = self.fock(&p)?;
            let e = self.electronic_energy(&p, &f);

            // Each channel gets its own chemical potential, because the multiplicity fixes each
            // channel's electron count separately. One shared level would let the two exchange
            // electrons and the multiplicity would drift away from what was asked for.
            let mut out = Vec::with_capacity(channels);
            (entropy, gap, partial) = (0.0, f64::INFINITY, false);
            for (c, fc) in f.iter().enumerate() {
                let solutions = solve_subsystems(fc, self.subsystems)?;
                let (fractions, mu, ts) = {
                    let _t = crate::timing::Timer::start("dc:fermi");
                    common_fermi(
                        &solutions,
                        self.capacity,
                        self.electrons[c],
                        self.dc.filling,
                    )?
                };
                out.push(assemble_density(
                    nao,
                    self.basis,
                    self.subsystems,
                    &solutions,
                    &fractions,
                    self.capacity,
                ));
                fermi[c] = mu;
                entropy += ts;
                gap = smallest_gap(&solutions, mu).min(gap);
                partial |= partly_filled(&solutions, &fractions);
            }

            let dp = p
                .iter()
                .zip(&out)
                .map(|(a, b)| rms_diff(a, b))
                .fold(0.0, f64::max);
            residual = dp;
            let de = (e - e_old).abs();
            e_old = e;
            if iter > 0 && de < self.dc.e_tol && dp < self.dc.p_tol {
                p = out;
                converged = true;
                break;
            }

            // Timed as one block: every step from here to the next density is a pass over an
            // `nao × nao` matrix, and they are only worth separating if the block is large.
            let _t = crate::timing::Timer::start("dc:diis");
            let extrapolated = match mixing {
                Mixing::Diis => {
                    diis.push(&p, &out);
                    diis.extrapolate()
                }
                Mixing::Damped(_) => None,
            };
            let step = match mixing {
                Mixing::Diis => self.dc.mixing,
                Mixing::Damped(step) => step.min(self.dc.mixing),
            };
            p = extrapolated.unwrap_or_else(|| {
                p.iter()
                    .zip(&out)
                    .map(|(old, new)| {
                        let mut mixed = old.clone();
                        for (m, o) in mixed.as_mut_slice().iter_mut().zip(new.as_slice()) {
                            *m += step * (o - *m);
                        }
                        mixed
                    })
                    .collect()
            });
        }

        let f = self.fock(&p)?;
        let (density, spin_density) = match p.as_slice() {
            [total] => (total.clone(), None),
            _ => (
                combined(&p[0], &p[1], 1.0),
                Some(combined(&p[0], &p[1], -1.0)),
            ),
        };
        let electronic_ev = self.electronic_energy(&p, &f)
            + crate::fock::long_range_energy_term(
                self.molecule,
                self.basis,
                self.params,
                self.core,
                &density,
            )?;
        let exchange_work = count_exchange_work(self.core, self.basis, &p[0]);
        Ok(DcState {
            channels: p,
            density,
            spin_density,
            electronic_ev,
            fermi_energies: fermi,
            entropy_ev: entropy,
            gap_ev: gap,
            partial,
            converged,
            residual,
            iterations,
            exchange_work,
        })
    }
}

impl DcState {
    fn free_energy(&self) -> f64 {
        self.electronic_ev - self.entropy_ev
    }
}

/// `a + sign · b`.
fn combined(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
    let mut out = a.clone();
    for (x, y) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *x += sign * y;
    }
    out
}

/// Analytic stress tensor (eV/Bohr³) at the converged divide-and-conquer density.
///
/// `σ_αβ = (1/Ω) ∂E/∂ε_αβ` with `Ω` the cell measure — volume in 3D, area in 2D, length in 1D.
///
/// # What it is and is not
///
/// Every term in this model is a function of pair separations alone, so the electronic and
/// core–core stresses are pair virials `Σ f_α δ_β` over the same image-aware pair list the
/// energy used; the long-range correction contributes its own strain derivative. All three are
/// taken from the **same pass** as the gradient rather than from a second loop, because a second
/// loop is a second chance to disagree about which pairs exist.
///
/// Like [`divide_conquer_gradient`], this is the fixed-density (Hellmann–Feynman) expression.
/// The divide-and-conquer density is not variational, so the `(∂E/∂P)(∂P/∂ε)` term does not
/// vanish and this is exact only in the limit where the buffer covers the cell —
/// `tests/dc_periodic.rs` measures that residual rather than asserting a tolerance.
///
/// A component touching a non-periodic axis is exactly zero: there is no cell length there to
/// differentiate with respect to.
pub fn divide_conquer_stress(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
    result: &DcResult,
) -> Result<crate::math::Mat3> {
    let prepared = options.prepared(molecule)?;
    let (molecule, options) = (&prepared.0, &prepared.1);
    let cell = molecule.cell.ok_or_else(|| {
        Am1Error::InvalidInput("a divide-and-conquer stress needs a periodic cell".into())
    })?;
    let basis = Basis::build(molecule, params)?;
    let neighbors =
        NeighborList::build_screened(molecule, options.realspace_cutoff, options.multipole_cutoff);

    let (_, mut virial) =
        crate::repulsion::core_core_gradient_and_virial(molecule, params, &neighbors)?;

    // The electronic virial contracts against whichever density the run produced: the total for
    // a restricted run, and the same total plus the reconstructed spin channels for an
    // unrestricted one, exactly as the gradient does.
    //
    // The open-shell branch used to be a refusal — the spin-resolved pair virial did not exist,
    // so the alternative was to contract the restricted expression against an open-shell density
    // and be wrong in the exchange channel by the spin split. It exists now
    // (`electronic_gradient_and_virial_fixed_density_spin`), and it is the same loop as the
    // restricted one with the exchange coefficient reading `Pα`/`Pβ` instead of half the total.
    let electronic = match &result.spin_density {
        None => {
            crate::gradient::electronic_gradient_and_virial_fixed_density(
                molecule,
                params,
                &basis,
                &neighbors,
                options.exchange_cutoff,
                &result.density,
            )?
            .1
        }
        Some(spin) => {
            // `Pα = (P_tot + S)/2`, `Pβ = (P_tot − S)/2`, as the unrestricted gradient does.
            let mut pa = result.density.clone();
            let mut pb = result.density.clone();
            {
                let (pas, pbs) = (pa.as_mut_slice(), pb.as_mut_slice());
                let (pts, ss) = (result.density.as_slice(), spin.as_slice());
                for i in 0..pts.len() {
                    pas[i] = 0.5 * (pts[i] + ss[i]);
                    pbs[i] = 0.5 * (pts[i] - ss[i]);
                }
            }
            crate::gradient::electronic_gradient_and_virial_fixed_density_spin(
                molecule,
                params,
                &basis,
                &neighbors,
                options.exchange_cutoff,
                &result.density,
                &pa,
                &pb,
            )?
            .1
        }
    };
    for (a, row) in virial.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            *v += electronic[a][b];
        }
    }

    // Long-range monopole correction: its own strain derivative, not a pair virial. Built *with*
    // the Klopman–Ohno tail, because the SCF this differentiates was converged with it.
    if let Some(monopole) = crate::pbc::ewald::LongRangeMonopole::for_model(
        molecule,
        params,
        &basis,
        &neighbors,
        options.ewald,
        options
            .klopman_ohno_tail
            .then_some(options.realspace_cutoff),
    )? {
        let charges = crate::pbc::ewald::net_charges(molecule, &basis, params, &result.density)?;
        let strain = monopole.energy_strain(molecule, &charges);
        for (a, row) in virial.iter_mut().enumerate() {
            for (b, v) in row.iter_mut().enumerate() {
                *v += strain[a][b];
            }
        }
        if let Some(s) = &monopole.surface {
            let strain = s.strain(&s.moments(&result.density))?;
            for (row, add) in virial.iter_mut().zip(&strain) {
                for (v, x) in row.iter_mut().zip(add) {
                    *v += x;
                }
            }
        }
    }

    let stress = crate::pbc::gradient::stress_from_virial(&cell, &virial);
    Ok(stress)
}

/// Nuclear gradient at the converged divide-and-conquer density.
///
/// This is the Hellmann–Feynman (fixed-density) gradient — the same expression the full SCF
/// uses, evaluated with the divide-and-conquer density in place of the variational one.
///
/// For a full SCF that expression is the *exact* derivative, because the energy is stationary
/// with respect to the density and the `(∂E/∂P)(dP/dR)` term vanishes identically. The
/// divide-and-conquer density is **not** stationary — it is assembled from separately
/// diagonalized blocks — so that term does not vanish, and this gradient is exact only in the
/// limit where the buffer covers the system.
///
/// `tests/divide_conquer.rs` measures the residual against a finite difference of the
/// divide-and-conquer energy itself and reports it as a function of buffer radius, rather than
/// asserting a tolerance that would only be describing one test system.
pub fn divide_conquer_gradient(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
    result: &DcResult,
) -> Result<Vec<Vec3>> {
    let prepared = options.prepared(molecule)?;
    let (molecule, options) = (&prepared.0, &prepared.1);
    let basis = Basis::build(molecule, params)?;
    // The same pair list the divide-and-conquer SCF used, so the force differentiates the energy
    // that was actually reported. Passing a molecular list here — which this did until the
    // periodic path was tested — silently produces a molecular gradient for a periodic cell.
    let neighbors =
        NeighborList::build_screened(molecule, options.realspace_cutoff, options.multipole_cutoff);
    let mut gradient =
        crate::repulsion::core_core_gradient_with_neighbors(molecule, params, &neighbors)?;

    let elec = match &result.spin_density {
        None => crate::gradient::electronic_gradient_fixed_density(
            molecule,
            params,
            &basis,
            &neighbors,
            options.exchange_cutoff,
            &result.density,
        )?,
        Some(spin) => {
            let mut pa = result.density.clone();
            let mut pb = result.density.clone();
            for (a, s) in pa.as_mut_slice().iter_mut().zip(spin.as_slice()) {
                *a = 0.5 * (*a + s);
            }
            for (b, s) in pb.as_mut_slice().iter_mut().zip(spin.as_slice()) {
                *b = 0.5 * (*b - s);
            }
            crate::gradient::electronic_gradient_fixed_density_spin(
                molecule,
                params,
                &basis,
                &neighbors,
                options.exchange_cutoff,
                &result.density,
                &pa,
                &pb,
            )?
        }
    };
    for (g, e) in gradient.iter_mut().zip(&elec) {
        *g += *e;
    }
    crate::gradient::add_long_range_force(
        molecule,
        params,
        options,
        &result.density,
        &mut gradient,
    )?;
    // The external field's force. `run_divide_conquer` already puts the field into `H_core`
    // through `options.core_build()`, so the energy carries it; without this the force would
    // differentiate a different energy from the one reported.
    crate::gradient::add_external_field_force(
        molecule,
        params,
        options,
        &result.density,
        &mut gradient,
    )?;
    Ok(gradient)
}

/// One step of a divide-and-conquer relaxation.
#[derive(Clone, Debug)]
pub struct DcOptStep {
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub max_gradient: f64,
    pub positions: Vec<Vec3>,
}

/// What a divide-and-conquer relaxation produced.
///
/// Separate from [`crate::optimizer::OptResult`] because the two carry different results:
/// `OptResult` holds an [`crate::Am1Result`] and this holds a [`DcResult`], which reports the
/// subsystem count, the operation counters and the small-gap warning that a full SCF has no
/// notion of. Making one type serve both would mean dropping whichever half the caller wanted.
#[derive(Clone, Debug)]
pub struct DcOptResult {
    pub molecule: Molecule,
    pub dc: DcResult,
    pub converged: bool,
    /// Steps taken: one less than there are points in [`Self::trajectory`].
    pub iterations: usize,
    pub termination: crate::optimizer::Termination,
    pub trajectory: Vec<DcOptStep>,
}

/// Relax a geometry with the divide-and-conquer SCF supplying every energy and gradient.
///
/// # Why this is its own driver rather than a flag on `optimize`
///
/// The quasi-Newton step is shared — this uses [`crate::optimizer::Lbfgs`], the same memory and
/// the same two guards as the molecular and periodic relaxations, so there is one implementation
/// of the recursion in the crate and not three. What is not shared is the *result*: the loop has
/// to carry a `DcResult` through, and the two result types have no useful supertype. This is the
/// same split [`crate::pbc::optimizer`] made, for the same reason.
///
/// # Which function is descended
///
/// The divide-and-conquer energy at each geometry, not the full-SCF one: that is what
/// [`divide_conquer_gradient`] differentiates, up to the truncation. Where the two part ways the
/// force is followed, within a tolerance of 1e-4 eV per atom.
///
/// # Fermi smearing and the free energy
///
/// Subsystem levels are filled against a common chemical potential with a finite `kt`
/// ([`DcOptions::filling`]), so the quantity that is variational is the free energy `E − TS`, not
/// `E`, and that is what the line search descends here.
///
/// The analytic force is the derivative of `E − TS` and not of `E` (`tests/dc_optimize.rs`
/// measures it on a system with partly filled levels), so it is the right function to descend.
///
/// # The subsystems stay put while the atoms move
///
/// The energy steps when an atom enters or leaves a buffer, and a line search cannot cross a
/// step. So the subsystems and the blocks kept are those of the starting geometry until the
/// forces have converged, and are then settled anew, until a geometry is converged with its own.
pub fn optimize_divide_conquer(
    molecule: &Molecule,
    params: &Am1Parameters,
    scf_options: &Am1Options,
    dc_options: &DcOptions,
    opt: &crate::optimizer::OptOptions,
) -> Result<DcOptResult> {
    crate::optimizer::check_force_tolerance(opt.gtol)?;
    use crate::optimizer::{
        check_bounded, flatten, flatten_grad, limit_atom_steps, max_abs, minimize, set_positions,
        unflatten, Descent, Point, Termination,
    };
    let options = scf_options.prepared(molecule)?.1;
    check_bounded(molecule, &options)?;
    dc_options.validate()?;
    let evaluate = |x: Vec<f64>, fixed: &[Subsystem]| -> Result<Point<(Molecule, DcResult)>> {
        let mut m = molecule.clone();
        set_positions(&mut m, &x);
        let dc = run_on_subsystems(&m, params, &options, dc_options, Some(fixed))?;
        if !dc.converged {
            return Err(Am1Error::ScfNotConverged {
                iterations: dc.iterations,
                error: dc.residual,
            });
        }
        let gradient = flatten_grad(&divide_conquer_gradient(&m, params, &options, &dc)?);
        Ok(Point {
            x,
            energy: dc.free_energy_ev(),
            converged: max_abs(gradient.iter().copied()) < opt.gtol,
            gradient,
            edge: false,
            state: (m, dc),
        })
    };
    let step_of = |p: &Point<(Molecule, DcResult)>| DcOptStep {
        energy_ev: p.state.1.total_ev,
        heat_of_formation_kcal: p.state.1.heat_of_formation_kcal,
        max_gradient: max_abs(p.gradient.iter().copied()),
        positions: unflatten(&p.x),
    };

    let mut trajectory = Vec::new();
    let mut iterations = 0;
    let mut subsystems = subsystems_of(molecule, params, &options, dc_options)?;
    let mut at = evaluate(flatten(molecule), &subsystems)?;
    trajectory.push(step_of(&at));
    let mut termination = Termination::Converged;
    for _ in 0..MAX_ROUNDS {
        let how = Descent {
            max_iter: opt.max_iter.saturating_sub(iterations),
            history: opt.history,
            // How far the force may lead uphill: it is not exactly the slope of this energy (see
            // `divide_conquer_gradient`), and in a conjugated molecule the two disagree by this
            // much. Following the force ends nearer the minimum of the full SCF.
            noise: 1.0e-4 * molecule.atoms.len() as f64,
            limit: &limit_atom_steps,
        };
        let (end, steps, why) = minimize(
            at,
            &how,
            |x| evaluate(x, &subsystems),
            |p| trajectory.push(step_of(p)),
        )?;
        iterations += steps;
        termination = why;
        // The atoms have moved, and the subsystems this geometry gets on its own may be others.
        let fresh = subsystems_of(&end.state.0, params, &options, dc_options)?;
        let same = subsystems == fresh;
        at = end;
        if same {
            break;
        }
        // However the round ended, what is returned has the energy and the forces that a calculation
        // on it gives.
        subsystems = fresh;
        at = evaluate(at.x, &subsystems)?;
        trajectory.push(step_of(&at));
        // With other subsystems a lower energy may well be found.
        let go_on = matches!(
            termination,
            Termination::Converged | Termination::LineSearch
        );
        if !go_on || iterations >= opt.max_iter {
            break;
        }
    }
    if termination == Termination::Converged && !at.converged {
        // The subsystems would not settle.
        termination = Termination::IterationLimit;
    }
    Ok(DcOptResult {
        molecule: at.state.0,
        dc: at.state.1,
        converged: termination == Termination::Converged && at.converged,
        iterations,
        termination,
        trajectory,
    })
}

/// Times the subsystems are settled anew during a relaxation.
const MAX_ROUNDS: usize = 6;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Atom;

    fn chain(n: usize) -> Molecule {
        // A line of hydrogens, spaced so the partition has something to separate.
        Molecule::new(
            (0..n)
                .map(|i| Atom {
                    z: 1,
                    position: Vec3::new(i as f64 * 1.6, 0.0, 0.0),
                })
                .collect(),
        )
    }

    #[test]
    fn the_partition_is_disjoint_and_covers_every_atom() {
        let m = chain(37);
        let cores = partition_atoms(&m, 5);
        let mut seen = vec![0usize; 37];
        for core in &cores {
            assert!(core.len() <= 5, "a core exceeded the requested size");
            for &a in core {
                seen[a] += 1;
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "every atom must belong to exactly one core, got {seen:?}"
        );
    }

    #[test]
    fn a_single_core_reproduces_the_whole_system() {
        let m = chain(6);
        let cores = partition_atoms(&m, 100);
        assert_eq!(cores.len(), 1);
        assert_eq!(cores[0].len(), 6);
    }
}
