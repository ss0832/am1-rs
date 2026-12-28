// SPDX-License-Identifier: GPL-3.0-or-later

//! k-point self-consistent field for a periodic NDDO cell.
//!
//! # Why this exists, and what it fixes
//!
//! The Γ-only path works with one Bloch-summed Hamiltonian and one density matrix. That is
//! exact for the *energy expression*, but it carries a defect that no amount of care in the
//! assembly removes: at Γ the real-space density matrix does not decay. `P(0,T) = P(Γ)` for
//! every translation, so NDDO's two-centre exchange — whose integral falls off only as `1/R`
//! — sums to infinity, and the Γ path has to taper it away by hand.
//!
//! Sampling k restores the physics. The real-space density matrix becomes
//!
//! ```text
//! P(0,T) = Σ_k w_k e^{−ik·T} P(k)
//! ```
//!
//! and for a gapped system that sum decays with `|T|` because the phases interfere. The
//! exchange then converges on its own, and the truncation stops being an approximation and
//! becomes a screening threshold.
//!
//! # Structure of the working equations
//!
//! NDDO's differential-overlap neglect decides which real-space block each term lands in, and
//! it is worth being explicit because it is what makes this tractable:
//!
//! * **Electron–core attraction** couples `μ` and `ν` on the *same* atom, so it contributes to
//!   `H(0,0)` only — for every translation of the partner. It never enters `H(0,T≠0)`.
//! * **Resonance** `½(β_μ+β_ν) S_μν` couples atoms across a translation, so it fills
//!   `H(0,T)`. The overlap decays exponentially, so these blocks die quickly with `|T|`.
//! * **Coulomb** couples on-site charge distributions, so it lands in `F(0,0)`, again summed
//!   over all partner translations.
//! * **Exchange** couples `μ` on one atom with `λ` on a partner across a translation, so it
//!   fills `F(0,T)` and contracts against `P(0,T)` — the element that actually decays.
//!
//! Because `S(k) = I` in NDDO, each k-point is a plain Hermitian eigenproblem, not a
//! generalized one.

use std::collections::HashMap;

use crate::basis::Basis;
use crate::error::{Am1Error, Result};
use crate::fermi::Filling;
use crate::hamiltonian::{exchange_taper, PairIntegral};
use crate::integrals::pair_two_electron;
use crate::lattice::{ImageOffset, Lattice};
use crate::linalg::Matrix;
use crate::neighbors::NeighborList;
use crate::overlap::diatom_overlap;
use crate::params::Am1Parameters;
use crate::pbc::complex::CMatrix;
use crate::pbc::kpoints::{KMesh, KPoint};
use crate::pbc::scf_loop::{Controls, Cycle, Outcome};
use crate::system::Molecule;

/// Controls for a periodic calculation.
#[derive(Clone, Debug)]
pub struct PbcOptions {
    pub kmesh: KMesh,
    /// An explicit k-point list, overriding [`PbcOptions::kmesh`] when present.
    ///
    /// Weights must sum to 1. This exists so that a response calculation and the ground state it
    /// is built on can be made to sample *exactly* the same points: `kmesh` describes a family of
    /// grids, and "the same grid" is not something two call sites can be relied on to agree about
    /// once shifts and non-periodic-axis collapse are in play. See [`crate::pbc::dfpt`].
    pub kpoints: Option<Vec<KPoint>>,
    /// Merge `k` with `−k`. Exact for a real Hamiltonian and halves the diagonalizations.
    /// Ignored when [`PbcOptions::kpoints`] is given — an explicit list is taken as written.
    pub fold_time_reversal: bool,
    /// Cutoff (Bohr) on the lattice **translation** for the image sums.
    ///
    /// On the translation, not on the pair distance: the `1/R` monopole terms cancel only if
    /// every atom pair of an image is present, so a distance cutoff breaks charge neutrality.
    pub realspace_cutoff: f64,
    /// Distance (Bohr) at which the two-centre exchange is tapered off, or `None` to keep it
    /// all. With a converged k-mesh `P(0,T)` decays on its own and this is a screening
    /// threshold; at Γ-only it is a genuine approximation standing in for that decay.
    pub exchange_cutoff: Option<f64>,
    /// Never let the exchange reach past half the distance over which the sampled density matrix
    /// repeats (default on). On a k-mesh the repeat is the mesh times the cell.
    ///
    /// NDDO's two-centre exchange integral decays only as `1/R`, and a density matrix sampled on
    /// `N` k points repeats every `N` cells instead of decaying, so beyond that distance the same
    /// element is counted again. The error is not small: one water molecule in a 6 angstrom cube
    /// at Γ came out 138 eV too low before this limit existed. The limit is
    /// `min(exchange_cutoff, L/2)` with `L` the shortest repeat; a mesh whose limit would cut
    /// through a chemical bond is refused with an error naming the k-points needed.
    ///
    /// Forces, stresses and response properties are derivatives **at the resulting cutoff**. The
    /// optimizers hold it while they descend and settle it anew when the cell has changed.
    ///
    /// Turn this off only to study the unlimited sum.
    pub limit_exchange_to_mesh: bool,
    /// Sum the long-range monopole electrostatics by Ewald summation. See [crate::scf::Am1Options::ewald].
    pub ewald: bool,
    /// Add the analytic Klopman–Ohno `R⁻³` tail beyond the real-space cutoff.
    ///
    /// Without it the total energy drifts logarithmically with `realspace_cutoff` — measured at
    /// about 0.1 eV per unit `ln r_c` — because `γ_η − 1/R` decays as `R⁻³` and `Σ_T |T|⁻³`
    /// diverges in three dimensions. With it the `ln r_c` dependence cancels analytically against
    /// a stated reference length.
    ///
    /// On by default, and kept as a switch so the drift it removes can be *measured* rather than
    /// asserted — `tests/pbc_klopman_ohno_tail.rs` sweeps the cutoff both ways. See
    /// `src/pbc/tail.rs`.
    pub klopman_ohno_tail: bool,
    /// Electronic temperature (eV) for Fermi–Dirac filling. Zero selects sharp aufbau, which
    /// is only appropriate for a gapped system with a converged mesh.
    pub smearing_ev: f64,
    pub charge: f64,
    pub max_scf: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    /// The fraction of the new Fock matrix taken at each pass when [`Self::diis_history`] is
    /// below two. With DIIS, which is the default, nothing is mixed by a fixed fraction and this
    /// has no effect.
    pub mixing: f64,
    /// How many passes the SCF remembers for DIIS. `0` or `1` leaves plain linear mixing.
    ///
    /// Memory is `2 × depth` complex matrices per k point. Lower it before lowering anything
    /// else if a run is tight on memory.
    pub diis_history: usize,
    /// Fall back to direct minimization, or to optimal damping for partly filled bands, when DIIS
    /// stops making progress. Default `true`.
    ///
    /// See [`crate::pbc::scf_loop`] and [`ScfFallback`], which says whether it was needed.
    pub adaptive: bool,
    /// Examine the converged state, and go on to a lower one if it is a saddle point. Default
    /// `true`; it costs nothing for a closed shell with a wide gap. See [`PbcResult::stable`].
    pub check_stability: bool,
    /// Iteration cap for the k-point CPHF behind a periodic analytic Hessian.
    ///
    /// Was a private constant through 0.2.2. Separate from [`Self::max_scf`] because the response
    /// is a different fixed point from the ground state, and separate from
    /// [`crate::pbc::dfpt::DfptOptions::cpscf_max_iter`] because the q = 0 Hessian and the
    /// finite-q response are different solvers.
    pub cphf_max_iter: usize,
    /// Convergence threshold on the periodic CPHF residual, per perturbation.
    pub cphf_tol: f64,
    /// Refuse a **response** calculation whose converged ground state has fractional occupations.
    /// Default `true`; new in 0.2.3.
    ///
    /// Every response path in this crate derives from a fixed integer occupation, so a partially
    /// filled level is not a small error in the answer — it is a term the equations do not have.
    /// The CPHF path silently drops such a level from both the occupied and the virtual set, and
    /// DFPT freezes the occupation difference that weights each band pair. Through 0.2.2 both did
    /// this without a word, which made a metal look like a supported case.
    ///
    /// This does **not** gate smearing, which is often the only way to converge the ground state
    /// of a small-gap or coarsely sampled solid. The judgement is on the converged occupations, so
    /// a gapped system smeared at a `kT` well below its gap passes: at `kT = 0.05 eV` a 3 eV gap
    /// puts `exp(−30) ≈ 1e-13` in the conduction band. Widening `kT` is what breaks it, and a
    /// finer mesh is the remedy that does not.
    ///
    /// Setting it to `false` restores the 0.2.2 behaviour — the calculation runs and the result is
    /// wrong by the amount described above. There is no configurable tolerance because the cut is
    /// not a matter of taste: see [`crate::pbc::INTEGER_OCCUPATION_TOL`].
    pub require_integer_occupations: bool,
    /// Spin multiplicity `2S+1`. Anything above 1 selects the unrestricted path.
    pub multiplicity: usize,
    /// Force the unrestricted path even for a closed shell.
    pub unrestricted: bool,
    /// Accept an odd number of electrons per cell with [`Self::multiplicity`] 1. Default `false`.
    ///
    /// The one unpaired electron is then spread, half of each spin, over a half-filled band. That
    /// is a metal; for a cell holding a radical it is a state several eV too high, and through
    /// 0.2.3 it was returned for one without a word.
    pub allow_odd_electrons: bool,
    /// Uniform external electric field, in eV per (e·Bohr), or `None`.
    ///
    /// **Must be orthogonal to every periodic lattice vector** — normal to a slab, transverse to a
    /// chain — and a component along a periodic direction is an error naming itself. `F·R` shifts
    /// by `F·T` under translation by `T`, so the perturbation repeats with the lattice exactly
    /// when `F·T = 0`; along a periodic direction it is unbounded, and the object that replaces it
    /// there is the Berry-phase polarization ([`crate::pbc::berry`]), not a modified `F·R`.
    ///
    /// Refused outright under any cell through 0.2.1, which threw the well-defined cases out with
    /// the ill-defined one. The sign convention is [`crate::dipole`]'s, shared with the molecular
    /// field: `E(F) = E₀ − μ·F`.
    pub electric_field: Option<crate::math::Vec3>,
}

impl PbcOptions {
    /// Refuse settings no calculation can be run with.
    pub(crate) fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("e_tol", Some(self.e_tol)),
            ("p_tol", Some(self.p_tol)),
            ("cphf_tol", Some(self.cphf_tol)),
            ("realspace_cutoff", Some(self.realspace_cutoff)),
            ("exchange_cutoff", self.exchange_cutoff),
        ] {
            if let Some(v) = value.filter(|v| !(v.is_finite() && *v > 0.0)) {
                return Err(Am1Error::InvalidInput(format!(
                    "{name} must be a positive, finite number, got {v}"
                )));
            }
        }
        if !(self.smearing_ev >= 0.0 && self.smearing_ev.is_finite()) {
            return Err(Am1Error::InvalidInput(format!(
                "smearing_ev must be zero or a positive energy, got {}",
                self.smearing_ev
            )));
        }
        if !self.charge.is_finite() {
            return Err(Am1Error::InvalidInput(format!(
                "the charge must be finite, got {}",
                self.charge
            )));
        }
        if !(self.mixing > 0.0 && self.mixing <= 1.0) {
            return Err(Am1Error::InvalidInput(format!(
                "mixing is the fraction taken of the new Fock matrix, between 0 and 1, got {}",
                self.mixing
            )));
        }
        if self.max_scf == 0 {
            return Err(Am1Error::InvalidInput("max_scf must be at least 1".into()));
        }
        if self
            .electric_field
            .is_some_and(|f| f.to_array().iter().any(|v| !v.is_finite()))
        {
            return Err(Am1Error::InvalidInput(
                "the electric field must be finite".into(),
            ));
        }
        Ok(())
    }

    /// The k points this configuration actually samples: the explicit list if there is one,
    /// otherwise the resolved mesh.
    ///
    /// One accessor rather than a `kmesh.resolve(...)` at each call site, so that "which k points
    /// is this calculation using" has exactly one answer.
    pub fn resolve_kpoints(&self, cell: &crate::lattice::Lattice) -> Result<Vec<KPoint>> {
        if let Some(points) = &self.kpoints {
            if points.is_empty() {
                return Err(Am1Error::InvalidInput(
                    "the explicit k-point list is empty".into(),
                ));
            }
            for k in points {
                let finite = k.fractional.iter().all(|x| x.is_finite());
                if !(finite && k.weight > 0.0 && k.weight.is_finite()) {
                    return Err(Am1Error::InvalidInput(format!(
                        "a k point needs finite coordinates and a positive weight, got {:?} with \
                         weight {}",
                        k.fractional, k.weight
                    )));
                }
                let along_vacuum = (0..3).find(|&i| !cell.periodic[i] && k.fractional[i] != 0.0);
                if let Some(axis) = along_vacuum {
                    return Err(Am1Error::InvalidInput(format!(
                        "k point {:?} has a component along axis {axis}, which is not periodic",
                        k.fractional
                    )));
                }
            }
            let total: f64 = points.iter().map(|k| k.weight).sum();
            if (total - 1.0).abs() > crate::pbc::kpoints::WEIGHT_TOL {
                return Err(Am1Error::InvalidInput(format!(
                    "explicit k-point weights must sum to 1, they sum to {total}"
                )));
            }
            return Ok(points.clone());
        }
        self.kmesh.resolve(cell, self.fold_time_reversal)
    }
}

/// Pulay (DIIS) coefficients for a set of flattened fixed-point residuals.
///
/// Solves `min ‖Σ c_i r_i‖` subject to `Σ c_i = 1` through the bordered normal equations, and
/// returns `None` when the history is too short or the system is singular — in which case the
/// caller keeps whatever it was doing.
///
/// **Normalised and ridged.** Residual norms fall by many orders of magnitude over a solve, so an
/// unscaled `B` goes numerically singular long before the history is genuinely redundant; the
/// pivot guard then (correctly) refuses it and the acceleration silently stops. Dividing by the
/// largest entry and adding `1e-10` to the diagonal keeps the same solution and a usable
/// condition number.
///
/// Shared by the periodic SCF and the periodic CPSCF, which iterate different quantities to the
/// same fixed-point form.
pub fn pulay_coefficients(residuals: &[&[f64]]) -> Option<Vec<f64>> {
    let n = residuals.len();
    if n < 2 {
        return None;
    }
    let mut gram = vec![Vec::new(); n];
    for i in 0..n {
        gram[i] = (0..n)
            .map(|j| {
                if j > i {
                    0.0
                } else {
                    residuals[i]
                        .iter()
                        .zip(residuals[j])
                        .map(|(x, y)| x * y)
                        .sum()
                }
            })
            .collect();
    }
    for i in 0..n {
        for j in (i + 1)..n {
            gram[i][j] = gram[j][i];
        }
    }
    pulay_from_gram(&gram)
}

/// Incrementally maintained Gram matrix for a Pulay history.
///
/// # Why this exists
///
/// [`pulay_coefficients`] rebuilds `⟨r_i, r_j⟩` for **every pair** on every call: `n(n+1)/2` dot
/// products over vectors as long as the density. In the ground-state SCF that is once per
/// iteration and lost in the noise. In the CPSCF it is once per iteration **per perturbation**,
/// over the whole real-space response — and it measured as the largest single piece of the solve:
/// `cpscf:mix` was 17 % of a DFPT phonon run on zincblende AlP, more than the two-electron kernel
/// build it sits next to.
///
/// Almost all of that work is recomputed. Between one iteration and the next the history gains one
/// residual and loses at most one, so exactly one row of the Gram matrix is new. Keeping it costs
/// `depth²` floats — nothing beside the residuals themselves — and turns 55 dot products at depth
/// ten into 10.
pub struct PulayGram {
    /// Lower-triangle-complete `⟨r_i, r_j⟩`, indexed as the caller's history is.
    rows: Vec<Vec<f64>>,
}

impl Default for PulayGram {
    fn default() -> Self {
        Self::new()
    }
}

impl PulayGram {
    pub fn new() -> Self {
        Self { rows: Vec::new() }
    }

    /// Forget the oldest entry, mirroring a `history.remove(0)` on the caller's side.
    pub fn drop_oldest(&mut self) {
        if self.rows.is_empty() {
            return;
        }
        self.rows.remove(0);
        for row in &mut self.rows {
            row.remove(0);
        }
    }

    /// Coefficients for a history whose **last** entry is the one just added.
    ///
    /// Only that entry's row is computed; the rest is carried over. The caller is responsible for
    /// having called [`Self::drop_oldest`] whenever it trimmed the history, and a mismatch is
    /// caught rather than silently producing a Gram matrix of the wrong shape.
    pub fn push_and_solve(&mut self, history: &[&[f64]]) -> Option<Vec<f64>> {
        let n = history.len();
        if n == 0 {
            return None;
        }
        if self.rows.len() + 1 != n {
            // The caller and this got out of step. Rebuilding is correct and cheap next to being
            // wrong, and it means a future change to the history bookkeeping degrades to the old
            // cost rather than to a bad answer.
            self.rows.clear();
            for i in 0..n - 1 {
                self.rows.push(
                    (0..=i)
                        .map(|j| dot_slices(history[i], history[j]))
                        .collect(),
                );
            }
            for i in 0..n - 1 {
                for j in (i + 1)..n - 1 {
                    let v = self.rows[j][i];
                    self.rows[i].push(v);
                }
            }
        }
        let last = history[n - 1];
        let row: Vec<f64> = history.iter().map(|h| dot_slices(h, last)).collect();
        for (i, existing) in self.rows.iter_mut().enumerate() {
            existing.push(row[i]);
        }
        self.rows.push(row);
        if n < 2 {
            return None;
        }
        pulay_from_gram(&self.rows)
    }
}

fn dot_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The Pulay solve, given `⟨r_i, r_j⟩` already formed.
///
/// Split out so the incremental and the from-scratch paths share the scaling, the ridge and the
/// bordered solve rather than each carrying a copy of them.
pub(crate) fn pulay_from_gram(gram: &[Vec<f64>]) -> Option<Vec<f64>> {
    let n = gram.len();
    if n < 2 {
        return None;
    }
    let dim = n + 1;
    let mut b = Matrix::zeros(dim, dim);
    let mut scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let v = gram[i][j];
            b[(i, j)] = v;
            scale = scale.max(v.abs());
        }
        b[(i, n)] = -1.0;
        b[(n, i)] = -1.0;
    }
    if scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] /= scale;
        }
        b[(i, i)] += 1.0e-10;
    }
    let mut rhs = vec![0.0; dim];
    rhs[n] = -1.0;
    let c = crate::scf::solve_bordered_small(&b, &rhs)?;
    if c.iter().take(n).any(|v| !v.is_finite()) {
        return None;
    }
    Some(c)
}

impl Default for PbcOptions {
    fn default() -> Self {
        Self {
            kmesh: KMesh::Gamma,
            kpoints: None,
            fold_time_reversal: true,
            realspace_cutoff: 40.0,
            exchange_cutoff: Some(20.0),
            limit_exchange_to_mesh: true,
            ewald: true,
            klopman_ohno_tail: true,
            smearing_ev: 0.05,
            charge: 0.0,
            max_scf: 300,
            e_tol: 1.0e-8,
            p_tol: 1.0e-7,
            mixing: 0.3,
            diis_history: 8,
            adaptive: true,
            check_stability: true,
            // The values these were as private constants in pbc::hessian.
            cphf_max_iter: 200,
            cphf_tol: 1.0e-8,
            require_integer_occupations: true,
            multiplicity: 1,
            unrestricted: false,
            allow_odd_electrons: false,
            electric_field: None,
        }
    }
}

/// Real-space matrices indexed by lattice translation.
///
/// One `nao x nao` block per translation. Indexed through a map so a Bloch sum can walk the
/// translations in any order and a caller can ask for a particular one.
#[derive(Clone, Debug)]
pub struct RealSpaceBlocks {
    pub translations: Vec<ImageOffset>,
    pub blocks: Vec<Matrix>,
    index: HashMap<[i32; 3], usize>,
}

impl RealSpaceBlocks {
    pub fn zeros(translations: &[ImageOffset], nao: usize) -> Self {
        let index = translations
            .iter()
            .enumerate()
            .map(|(i, t)| (t.n, i))
            .collect();
        Self {
            translations: translations.to_vec(),
            blocks: translations
                .iter()
                .map(|_| Matrix::zeros(nao, nao))
                .collect(),
            index,
        }
    }

    #[inline]
    pub fn position(&self, offset: ImageOffset) -> Option<usize> {
        self.index.get(&offset.n).copied()
    }

    #[inline]
    pub fn get_mut(&mut self, offset: ImageOffset) -> Option<&mut Matrix> {
        self.position(offset).map(|i| &mut self.blocks[i])
    }

    #[inline]
    pub fn get(&self, offset: ImageOffset) -> Option<&Matrix> {
        self.position(offset).map(|i| &self.blocks[i])
    }

    /// The `T = 0` block, or an error naming what is missing.
    ///
    /// Almost every consumer wants this one block, and almost every one of them used to reach it
    /// with `.get(ImageOffset::origin()).unwrap()`. "The origin is always in the translation set"
    /// is a property of how that set is built, not something this type enforces — and if it ever
    /// stopped holding, a panic from inside an SCF iteration is the worst way to find out. These
    /// two accessors make the assumption explicit and cheap to propagate.
    pub fn origin(&self) -> Result<&Matrix> {
        self.get(ImageOffset::origin()).ok_or_else(Self::missing)
    }

    /// The `T = 0` block, mutably. See [`Self::origin`].
    pub fn origin_mut(&mut self) -> Result<&mut Matrix> {
        self.get_mut(ImageOffset::origin())
            .ok_or_else(Self::missing)
    }

    fn missing() -> Am1Error {
        Am1Error::InvalidInput(
            "a real-space matrix is missing its origin block, which every translation set must \
             contain"
                .into(),
        )
    }

    /// Add `other` block by block, in place.
    ///
    /// Blocks are matched by *translation*, not by position: two sets built from the same cutoff
    /// agree on both, but nothing here guarantees that, and a mismatched pair would otherwise add
    /// the wrong images together silently. A translation `other` has and `self` does not is
    /// skipped — `self` decides which images exist.
    pub fn add_assign(&mut self, other: &Self) {
        for (t, block) in other.translations.iter().zip(&other.blocks) {
            let Some(i) = self.position(*t) else { continue };
            for (a, b) in self.blocks[i]
                .as_mut_slice()
                .iter_mut()
                .zip(block.as_slice())
            {
                *a += *b;
            }
        }
    }

    /// [`Self::bloch_sum`] at **every** k point of a mesh, in one pass over the blocks.
    ///
    /// # Why this exists as a batch
    ///
    /// `bloch_sum` is `n_T · nao²` multiply-adds, and the SCF calls it once per k point per
    /// iteration — so the same `n_T · nao²` array of force constants is streamed `n_k` times an
    /// iteration, in a scalar loop through 2D indexing. On rutile GeO₂ with a 3×3×4 mesh that was
    /// **41 % of the whole calculation**, more than the eigendecompositions it feeds (16 %),
    /// which is not where the work in a periodic SCF belongs.
    ///
    /// Written across the whole mesh it is a matrix product. Pack the blocks as one `n_T × nao²`
    /// panel `B` and the phases as `n_k × n_T` matrices `C = cos(k·T)` and `S = sin(k·T)`; then
    /// every Bloch sum on the mesh is two GEMMs, `Re = C B` and `Im = S B`. Same arithmetic, but
    /// the panel is traversed **once** instead of `n_k` times and the inner loop is the blocked
    /// kernel rather than a scalar nest — the same rewrite, for the same reason, as
    /// `pbc::hessian::project_ov` and the density build below.
    ///
    /// The `n_T × nao²` panel is a copy of data the caller already holds, so peak memory doubles
    /// for the duration. That is bounded the same way the blocks are: `n_T` falls as the cell
    /// grows (fewer images fit inside the real-space cutoff) exactly as `nao²` rises, so the
    /// product grows linearly with system size, not quadratically.
    pub fn bloch_sum_all(&self, kpoints: &[KPoint]) -> Vec<CMatrix> {
        let nao = self.blocks.first().map(|m| m.rows).unwrap_or(0);
        let (n_t, n_k, width) = (self.blocks.len(), kpoints.len(), nao * nao);
        if n_k == 0 || n_t == 0 || nao == 0 {
            return (0..n_k).map(|_| CMatrix::zeros(nao)).collect();
        }
        let mut panel = Matrix::zeros(n_t, width);
        for (t, block) in self.blocks.iter().enumerate() {
            panel.as_mut_slice()[t * width..(t + 1) * width].copy_from_slice(block.as_slice());
        }
        let (mut cos, mut sin) = (Matrix::zeros(n_k, n_t), Matrix::zeros(n_k, n_t));
        for (ki, kp) in kpoints.iter().enumerate() {
            for (ti, t) in self.translations.iter().enumerate() {
                let (c, s) = kp.phase(*t);
                cos[(ki, ti)] = c;
                sin[(ki, ti)] = s;
            }
        }
        let re = cos.matmul(&panel);
        let im = sin.matmul(&panel);
        (0..n_k)
            .map(|ki| {
                let mut out = CMatrix::zeros(nao);
                out.re
                    .as_mut_slice()
                    .copy_from_slice(&re.as_slice()[ki * width..(ki + 1) * width]);
                out.im
                    .as_mut_slice()
                    .copy_from_slice(&im.as_slice()[ki * width..(ki + 1) * width]);
                out.hermitianize();
                out
            })
            .collect()
    }

    /// `M(k) = Σ_T e^{ik·T} M(0,T)`.
    ///
    /// For a whole mesh use [`Self::bloch_sum_all`], which does the same arithmetic as two matrix
    /// products over one pass of the blocks instead of `n_k` scalar passes.
    pub fn bloch_sum(&self, k: &KPoint) -> CMatrix {
        let nao = self.blocks.first().map(|m| m.rows).unwrap_or(0);
        let mut out = CMatrix::zeros(nao);
        for (t, block) in self.translations.iter().zip(&self.blocks) {
            let (c, s) = k.phase(*t);
            for i in 0..nao {
                for j in 0..nao {
                    let v = block[(i, j)];
                    if v != 0.0 {
                        out.re[(i, j)] += c * v;
                        out.im[(i, j)] += s * v;
                    }
                }
            }
        }
        out.hermitianize();
        out
    }

    /// `Σ_T Σ_μν A(0,T)_μν B(0,T)_μν`, the contraction the energy expression needs.
    pub fn contract(&self, other: &RealSpaceBlocks) -> f64 {
        let mut acc = 0.0;
        for (t, block) in self.translations.iter().zip(&self.blocks) {
            if let Some(o) = other.get(*t) {
                acc += block.frobenius_dot(o);
            }
        }
        acc
    }

    /// Largest magnitude in the block at `offset`, for decay diagnostics.
    pub fn block_norm(&self, offset: ImageOffset) -> f64 {
        self.get(offset)
            .map(|m| m.as_slice().iter().fold(0.0_f64, |a, v| a.max(v.abs())))
            .unwrap_or(0.0)
    }
}

/// Everything a converged periodic calculation produced.
#[derive(Clone, Debug)]
pub struct PbcResult {
    /// Total real-space density blocks (both spins summed).
    pub density: RealSpaceBlocks,
    /// Spin density `Pα − Pβ`, present only on the unrestricted path.
    pub spin_density: Option<RealSpaceBlocks>,
    /// True when the unrestricted path was used.
    pub unrestricted: bool,
    /// `Some(true)`: a minimum with respect to every lattice-periodic change of the bands.
    /// `Some(false)`: a lower state exists that the solver could not reach. `None`: not examined,
    /// because it was not asked for, bands are partly filled, or the SCF did not converge.
    pub stable: Option<bool>,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub total_ev: f64,
    pub band_energy_ev: f64,
    /// Chemical potential (eV). With a fixed multiplicity the two spin channels have separate
    /// Fermi levels; this is the higher of those that actually hold electrons.
    pub fermi_energy_ev: f64,
    /// `T·S`, eV.
    pub entropy_ev: f64,
    pub charges: Vec<f64>,
    pub k_points: usize,
    /// Passes of the run that led here. Other starts that were tried are not counted.
    pub iterations: usize,
    pub converged: bool,
    /// The largest overlap of an orbital of any atom with one of the atom's own periodic images. It
    /// says how far the cell is from one whose copies are separate atoms.
    pub max_image_overlap: f64,
    /// Set when the cell carries a net charge. See [`PbcResult::charged_cell_warning`].
    pub charged_cell_warning: Option<String>,
    /// What the adaptive fallback did, if anything. See [`ScfFallback`].
    pub fallback: ScfFallback,
}

/// What the SCF had to resort to; all zero for a run that converged the ordinary way.
///
/// See [`crate::pbc::scf_loop`] for the strategies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScfFallback {
    /// Fock matrices built in direct minimization.
    pub minimized_passes: usize,
    /// Passes made with optimal damping.
    pub damped_passes: usize,
    /// How many times the DIIS history was given up for it.
    pub diis_resets: usize,
    /// Saddle points left for a lower state.
    pub descents: usize,
}

/// The warning attached to any periodic result with a net charge.
///
/// * **`ewald` off**: the monopole lattice sum `Σ_T Q²/|T|` diverges, so the energy grows with the
///   cutoff.
/// * **3D**: the tin-foil sum defines the energy. It is that of the cell in a neutralizing
///   background, which interacts with its own images: it depends on the size of the cell.
/// * **1D / 2D**: the placement of the background is a convention, and nothing in the SCF path
///   chooses one, so the absolute energy is not defined.
///
/// The density, the charges and the forces are usable in every case. ASCII only: this reaches the
/// command line, whose output has to encode under a cp932 or C locale.
pub(crate) fn charged_cell_warning(charge: f64, n_periodic: usize, ewald: bool) -> Option<String> {
    if charge.abs() < 1.0e-9 {
        return None;
    }
    let head = format!("this cell carries a net charge of {charge:+}");
    if !ewald {
        return Some(format!(
            "{head}, and `ewald` is off, so no compensating background is applied. The monopole \
             lattice sum diverges: the TOTAL ENERGY IS NOT CONVERGED and grows without bound with \
             realspace_cutoff (measured: a +1 water cell in an 8 A cube moves 403 eV between a 20 \
             and a 130 Bohr cutoff). The density, the Mulliken charges and the forces are still \
             self-consistent, and energy differences at fixed cell and fixed cutoff are \
             meaningful. Turn `ewald` on. See docs/pbc.md."
        ));
    }
    Some(match n_periodic {
        3 => format!(
            "{head}. The total energy is that of the cell in the neutralizing background of the \
             tin-foil Ewald sum. It is converged, but the background and the periodic images are \
             part of it: it changes with the size of the cell, as the inverse of its length, and \
             is not the energy of an isolated ion. See docs/pbc.md."
        ),
        d => format!(
            "{head}, in {d}D. The monopole lattice sum is applied, but the neutralizing \
             background's placement is a CONVENTION this code has not chosen: a charged slab's \
             energy depends on where the compensating sheet sits, and a charged line's potential \
             diverges logarithmically. So the ABSOLUTE ENERGY IS NOT DEFINED here, and neither are \
             comparisons across cells, the stress and the equilibrium cell. The density, the \
             Mulliken charges and the forces are self-consistent and usable, and so are energy \
             differences at a fixed cell. See docs/pbc.md."
        ),
    })
}

/// The largest overlap between an orbital of one atom and one of another, over all mixtures of the
/// orbitals of each, so that it does not depend on the axes: the largest singular value.
fn largest_overlap(s: &[[f64; 4]; 4], n: usize) -> Result<f64> {
    let mut squared = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            squared[(i, j)] = (0..n).map(|k| s[k][i] * s[k][j]).sum();
        }
    }
    let (values, _) = crate::linalg::symmetric_eigen(&squared)?;
    Ok(values.last().copied().unwrap_or(0.0).max(0.0).sqrt())
}

impl PbcResult {
    /// `E − TS`, the quantity that is variational at finite electronic temperature.
    pub fn free_energy_ev(&self) -> f64 {
        self.total_ev - self.entropy_ev
    }
    /// Energy extrapolated to `T → 0`.
    pub fn extrapolated_energy_ev(&self) -> f64 {
        self.total_ev - 0.5 * self.entropy_ev
    }
}

/// Per-pair integrals plus the translation they belong to.
pub(crate) struct PeriodicPairs {
    pub(crate) pairs: Vec<PairIntegral>,
    /// Largest image overlap seen while building, for the ZDO diagnostic.
    pub(crate) max_image_overlap: f64,
}

/// Build the real-space core Hamiltonian blocks and the pair integrals.
/// A converged density, split into the channels a Fock build's **exchange** contracts against.
///
/// Returns `(densities, fill)`: one density restricted, `P^α = (P + S)/2` and `P^β = (P − S)/2`
/// unrestricted; `fill` is what one orbital holds, `2` or `1`. The exchange weight is the
/// complement — `0.5` when a single channel stands for both spins, `1.0` otherwise — so that
/// `scale · P^σ` is the same object either way and a closed shell gives the restricted answer
/// back exactly.
///
/// Shared by the `q = 0` response ([`crate::pbc::hessian`]) and the finite-`q` one
/// ([`crate::pbc::dfpt`]) rather than written twice: the split, the weight and their consistency
/// are the whole content of the open-shell generalisation, and two copies is two places for them
/// to drift.
pub(crate) fn spin_channel_densities(scf: &PbcResult) -> (Vec<RealSpaceBlocks>, f64) {
    let total = &scf.density;
    match &scf.spin_density {
        Some(spin) => {
            let mut alpha = total.clone();
            let mut beta = total.clone();
            for (t, s) in spin.translations.iter().zip(&spin.blocks) {
                if let Some(a) = alpha.get_mut(*t) {
                    for (v, d) in a.as_mut_slice().iter_mut().zip(s.as_slice()) {
                        *v = 0.5 * (*v + *d);
                    }
                }
                if let Some(b) = beta.get_mut(*t) {
                    for (v, d) in b.as_mut_slice().iter_mut().zip(s.as_slice()) {
                        *v = 0.5 * (*v - *d);
                    }
                }
            }
            (vec![alpha, beta], 1.0)
        }
        None => (vec![total.clone()], 2.0),
    }
}

/// The exchange weight that goes with [`spin_channel_densities`]'s `fill`.
#[inline]
pub(crate) fn exchange_scale_for(fill: f64) -> f64 {
    // A midpoint test rather than `fill == 2.0`. `fill` is only ever assigned the literals `2.0`
    // and `1.0` by [`spin_channel_densities`], so the two are equivalent today — but this function
    // is the single place the open-shell factor conventions meet, and a `fill` that ever came out
    // of an arithmetic expression rather than a literal would take the wrong branch in silence.
    // What would catch it — forcing UHF on a closed shell — is sharp, but it lives three modules
    // away, and the cost of not needing it here is one comparison.
    if fill > 1.5 {
        0.5
    } else {
        1.0
    }
}

/// A uniform field is a lattice-periodic perturbation only when it is orthogonal to every
/// periodic lattice vector; reject it otherwise, naming the offending component.
///
/// `F·R` shifts by `F·T` under translation by `T`, so the perturbation repeats with the lattice
/// exactly when `F·T = 0` for every `T`. A slab in a normal field and a chain in a transverse
/// field satisfy that and are ordinary calculations. A field **along** a periodic direction does
/// not, and no amount of care in the assembly fixes it: the potential is unbounded, the spectrum
/// has no lower bound, and the object that replaces `F·R` there is the Berry-phase polarization —
/// see [`crate::pbc::berry`] and `docs/pbc.md`.
pub(crate) fn check_periodic_field(molecule: &Molecule, field: crate::math::Vec3) -> Result<()> {
    let Some(cell) = molecule.cell else {
        return Ok(());
    };
    let along = cell.periodic_component(field);
    let per_angstrom = crate::constants::ANGSTROM_TO_BOHR;
    if along.norm() > 1.0e-10 * field.norm().max(1.0) {
        return Err(Am1Error::InvalidInput(format!(
            "the electric field has a component ({:.4}, {:.4}, {:.4}) V/angstrom along a periodic \
             direction, where `F.R` is unbounded and the perturbation is not lattice-periodic. A field \
             orthogonal to every lattice vector -- normal to a slab, transverse to a chain -- is \
             supported. The linear response along a periodic direction is the \
             polarizability of the cell (`polarizability` and `dielectric` in Python and Rust).",
            along.x * per_angstrom,
            along.y * per_angstrom,
            along.z * per_angstrom
        )));
    }
    Ok(())
}

pub(crate) fn build_realspace_core(
    molecule: &Molecule,
    basis: &Basis,
    params: &Am1Parameters,
    neighbors: &NeighborList,
    translations: &[ImageOffset],
    exchange_cutoff: Option<f64>,
    electric_field: Option<crate::math::Vec3>,
) -> Result<(RealSpaceBlocks, PeriodicPairs)> {
    use rayon::prelude::*;

    let nao = basis.nao;
    let mut h = RealSpaceBlocks::zeros(translations, nao);

    // Diagonal U_ss / U_pp go into the T = 0 block.
    {
        let origin = h
            .get_mut(ImageOffset::origin())
            .ok_or_else(|| Am1Error::InvalidInput("the origin translation is missing".into()))?;
        for (mu, ao) in basis.aos.iter().enumerate() {
            let elem = params.element(ao.z)?;
            origin[(mu, mu)] = if ao.orb == 0 { elem.u_ss } else { elem.u_pp };
        }
    }

    // The external field, on the `T = 0` block only.
    //
    // On that block alone because `F·R` is an *on-site* operator in NDDO: it couples `μ` and `ν`
    // on the same atom, exactly like the diagonal above. It carries no Bloch phase, which is what
    // makes it representable at all — and is legitimate only when `F` is orthogonal to every
    // periodic lattice vector, checked in [`check_periodic_field`].
    if let Some(field) = electric_field {
        check_periodic_field(molecule, field)?;
        let hf = crate::dipole::field_hamiltonian(molecule, basis, params, field)?;
        let origin = h.origin_mut()?;
        for (hv, fv) in origin.as_mut_slice().iter_mut().zip(hf.as_slice()) {
            *hv += fv;
        }
    }

    type Computed = (
        usize,
        usize,
        ImageOffset,
        f64,
        crate::integrals::PairTwoElec,
        [[f64; 4]; 4],
    );
    let computed: Vec<Computed> = neighbors
        .pairs
        .par_iter()
        .map(|p| -> Result<Computed> {
            let eu = params.element(molecule.atoms[p.i].z)?;
            let ev = params.element(molecule.atoms[p.j].z)?;
            let heavy_first = eu.has_p() || !ev.has_p();
            let (a, b, delta, offset) = if heavy_first {
                (p.i, p.j, p.delta, p.offset)
            } else {
                (p.j, p.i, p.delta * -1.0, p.offset.negated())
            };
            let (ea, eb) = (
                params.element(molecule.atoms[a].z)?,
                params.element(molecule.atoms[b].z)?,
            );
            let r = delta.norm();
            let te = pair_two_electron(ea, eb, delta / r, r);
            let pos_a = molecule.atoms[a].position;
            let s_block = diatom_overlap(ea, pos_a, eb, pos_a + delta)?;
            Ok((a, b, offset, r, te, s_block))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut pairs = Vec::with_capacity(computed.len());
    let mut max_image_overlap = 0.0_f64;

    for (a, b, offset, r, te, s_block) in computed {
        let (ea, eb) = (
            params.element(molecule.atoms[a].z)?,
            params.element(molecule.atoms[b].z)?,
        );
        let (off_a, off_b) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        // Electron-core attraction lands on the on-site (T = 0) blocks, whatever the partner's
        // translation: NDDO couples mu and nu on the same atom here.
        {
            let origin = h.origin_mut()?;
            for i in 0..na {
                for j in 0..na {
                    origin[(off_a + i, off_a + j)] += te.e1b[i][j];
                }
            }
            for i in 0..nb {
                for j in 0..nb {
                    origin[(off_b + i, off_b + j)] += te.e2a[i][j];
                }
            }
        }

        // Resonance fills the T block and, for the mirror pair, the -T block.
        if a == b && !offset.is_origin() {
            max_image_overlap = max_image_overlap.max(largest_overlap(&s_block, na)?);
        }
        let beta = |elem: &crate::params::Am1Element, orb: u8| {
            if orb == 0 {
                elem.beta_s
            } else {
                elem.beta_p
            }
        };
        let forward: Vec<(usize, usize, f64)> = (0..na)
            .flat_map(|i| {
                let bi = beta(ea, basis.aos[off_a + i].orb);
                (0..nb).map(move |j| (i, j, bi))
            })
            .map(|(i, j, bi)| {
                let bj = beta(eb, basis.aos[off_b + j].orb);
                (i, j, 0.5 * (bi + bj) * s_block[i][j])
            })
            .collect();

        if let Some(block) = h.get_mut(offset) {
            for &(i, j, v) in &forward {
                block[(off_a + i, off_b + j)] += v;
            }
        }
        if let Some(block) = h.get_mut(offset.negated()) {
            for &(i, j, v) in &forward {
                block[(off_b + j, off_a + i)] += v;
            }
        }

        let exchange_scale = match exchange_cutoff {
            Some(rc) => exchange_taper(r, rc),
            None => 1.0,
        };
        pairs.push(PairIntegral {
            a,
            b,
            offset,
            r,
            exchange_scale,
            te,
        });
    }

    Ok((
        h,
        PeriodicPairs {
            pairs,
            max_image_overlap,
        },
    ))
}

/// Build the real-space Fock blocks for one spin channel.
///
/// `total_origin` is the **total** on-site density (both spins), which is what the Coulomb
/// terms see. `spin` carries the same-spin density blocks that the exchange contracts
/// against, scaled by `spin_scale`. A restricted calculation passes the total density with
/// `spin_scale = 0.5`; an unrestricted one passes that channel's own blocks with
/// `spin_scale = 1`, so one routine serves both.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_realspace_fock(
    core: &RealSpaceBlocks,
    pairs: &PeriodicPairs,
    total_origin: &Matrix,
    spin: &RealSpaceBlocks,
    spin_scale: f64,
    basis: &Basis,
    molecule: &Molecule,
    params: &Am1Parameters,
    long_range: Option<&crate::pbc::ewald::LongRangeMonopole>,
) -> Result<RealSpaceBlocks> {
    let nao = basis.nao;
    let mut f = core.clone();
    let p0 = total_origin;
    let ps0 = spin
        .get(ImageOffset::origin())
        .ok_or_else(|| Am1Error::InvalidInput("density is missing the origin block".into()))?;

    // Long-range monopole correction. It is a shift on each atom's own diagonal and carries no
    // Bloch phase, so it belongs entirely to the `T = 0` block — the same `−V_a` the molecular
    // path applies in `crate::fock::build_fock_spin_with`.
    if let Some(correction) = long_range {
        let v = crate::fock::long_range_potential_from_delta(
            molecule,
            basis,
            params,
            &correction.delta,
            total_origin,
        )?;
        let origin = f.origin_mut()?;
        for (a, va) in v.iter().enumerate() {
            let off = basis.atom_offset[a];
            for k in 0..basis.atom_norb[a] {
                origin[(off + k, off + k)] -= va;
            }
        }
        if let Some(surface) = &correction.surface {
            surface.add_to_fock(origin, &surface.potentials(&surface.moments(total_origin)));
        }
    }

    // One-centre (intra-atomic) two-electron terms, on the T = 0 block.
    {
        let origin = f.origin_mut()?;
        for (ia, atom) in molecule.atoms.iter().enumerate() {
            let elem = params.element(atom.z)?;
            let off = basis.atom_offset[ia];
            let n = basis.atom_norb[ia];
            let (gss, gsp, gpp, gp2, hsp) = (elem.g_ss, elem.g_sp, elem.g_pp, elem.g_p2, elem.h_sp);
            for mu in 0..n {
                for nu in 0..n {
                    let mut acc = 0.0;
                    for la in 0..n {
                        for si in 0..n {
                            acc += p0[(off + la, off + si)]
                                * crate::fock::oc_two_electron(
                                    mu, nu, la, si, gss, gsp, gpp, gp2, hsp,
                                );
                            acc -= spin_scale
                                * ps0[(off + la, off + si)]
                                * crate::fock::oc_two_electron(
                                    mu, la, nu, si, gss, gsp, gpp, gp2, hsp,
                                );
                        }
                    }
                    origin[(off + mu, off + nu)] += acc;
                }
            }
        }
    }

    for pair in &pairs.pairs {
        let te = &pair.te;
        let (oa, ob) = (basis.atom_offset[pair.a], basis.atom_offset[pair.b]);
        let (na, nb) = (te.norb_i, te.norb_j);

        // Coulomb: on-site blocks, from the partner's on-site density. Lands on T = 0.
        //
        // # In the packed pair basis, both directions at once
        //
        // `(μν|λσ)` depends on `(μ,ν)` and `(λ,σ)` only through their packed indices — that is how
        // `w` is stored — so a `4×4×4×4` nest visits each stored integral 2.56 times over and
        // recomputes `pack` for every visit. Folding each on-site density onto the same packed
        // index first (`pd[p] = Σ_{pack(λ,σ)=p} P_{λσ}`, exact: the two off-diagonal orderings are
        // summed rather than assumed equal) turns the whole thing into one pass over `w`:
        //
        // ```text
        // ja[p] = Σ_q w[p][q] pd_b[q]        the potential atom b exerts on atom a
        // jb[q] = Σ_p pa_a[p] w[p][q]        and the one a exerts on b
        // ```
        //
        // `10 × 10` multiply-adds on contiguous rows instead of `2 × 256` through a strided
        // symmetric matrix, with the pair loop running to a 40 Bohr translation cutoff — this is
        // the crate's innermost periodic loop. The molecular path has contracted this way since
        // 0.1 (`fock::pair_contributions`); the periodic one was still the naive nest.
        {
            let (nbra, nket) = (te.packed_bras(), te.packed_kets());
            let mut pd_b = [0.0_f64; 10];
            let mut pa_a = [0.0_f64; 10];
            for la in 0..nb {
                for si in 0..nb {
                    pd_b[crate::integrals::PACK[la][si]] += p0[(ob + la, ob + si)];
                }
            }
            for mu in 0..na {
                for nu in 0..na {
                    pa_a[crate::integrals::PACK[mu][nu]] += p0[(oa + mu, oa + nu)];
                }
            }
            let mut ja = [0.0_f64; 10];
            let mut jb = [0.0_f64; 10];
            for p in 0..nbra {
                let row = te.w_row(p);
                let mut acc = 0.0;
                for (q, w) in row.iter().enumerate().take(nket) {
                    acc += w * pd_b[q];
                    jb[q] += pa_a[p] * w;
                }
                ja[p] = acc;
            }
            let origin = f.origin_mut()?;
            for mu in 0..na {
                for nu in 0..na {
                    origin[(oa + mu, oa + nu)] += ja[crate::integrals::PACK[mu][nu]];
                }
            }
            for la in 0..nb {
                for si in 0..nb {
                    origin[(ob + la, ob + si)] += jb[crate::integrals::PACK[la][si]];
                }
            }
        }

        // Exchange: couples atom a in cell 0 with atom b in cell T, so it lands in F(0,T) and
        // contracts against P(0,T) -- the element that decays once k is sampled.
        if pair.exchange_scale == 0.0 {
            continue;
        }
        let pt = match spin.get(pair.offset) {
            Some(m) => m,
            None => continue,
        };
        // `K(μ_a, λ_b) = Σ_{ν,σ} P(0,T)_{ν_a σ_b} (μν|λσ)`. The bra row is hoisted out of the
        // `(λ, σ)` loop — sixteen row lookups per pair instead of two hundred and fifty-six.
        // `P(0,T)` couples two different atoms, so unlike the Coulomb term above it has no
        // symmetry to fold and stays a `4×4` contraction.
        let mut k_block = vec![0.0; na * nb];
        let weight = -spin_scale * pair.exchange_scale;
        for mu in 0..na {
            for nu in 0..na {
                let row = te.two_e_row(mu, nu);
                for si in 0..nb {
                    let p = pt[(oa + nu, ob + si)];
                    if p == 0.0 {
                        continue;
                    }
                    for la in 0..nb {
                        k_block[mu * nb + la] += weight * p * row[crate::integrals::PACK[la][si]];
                    }
                }
            }
        }
        if let Some(block) = f.get_mut(pair.offset) {
            for mu in 0..na {
                for la in 0..nb {
                    block[(oa + mu, ob + la)] += k_block[mu * nb + la];
                }
            }
        }
        if let Some(block) = f.get_mut(pair.offset.negated()) {
            for mu in 0..na {
                for la in 0..nb {
                    block[(ob + la, oa + mu)] += k_block[mu * nb + la];
                }
            }
        }
    }

    debug_assert_eq!(f.blocks[0].rows, nao);
    Ok(f)
}

/// Run a periodic NDDO SCF.
pub fn run_pbc_scf(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &PbcOptions,
) -> Result<PbcResult> {
    run_pbc_scf_with_k_terms(molecule, params, options, None)
}

/// [`run_pbc_scf`], with an extra **k-resolved** term added to each `H(k)` before it is
/// diagonalized.
///
/// `k_terms`, when given, must be one Hermitian `nao × nao` matrix per k point, in the order
/// [`PbcOptions::resolve_kpoints`] returns them — so a caller that wants a specific alignment
/// should pass its k list through [`PbcOptions::kpoints`] rather than trusting two meshes to agree.
///
/// The one caller is the finite-field driver ([`crate::pbc::finite_field`]). The Berry-phase field
/// operator is built from the coefficients at *neighbouring* k points, so it is not the Bloch sum
/// of anything in real space and cannot enter through `H_core` the way a molecular `F·R` does. It
/// is held fixed through one SCF here and refreshed by that driver's outer loop.
pub(crate) fn run_pbc_scf_with_k_terms(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &PbcOptions,
    k_terms: Option<&[CMatrix]>,
) -> Result<PbcResult> {
    let prepared = options.prepared(molecule)?;
    let (molecule, options) = (&prepared.0, &prepared.1);
    crate::linalg::enable_parallelism();
    let cell: Lattice = molecule
        .cell
        .ok_or_else(|| Am1Error::InvalidInput("a periodic calculation needs a cell".into()))?;
    if cell.n_periodic() == 0 {
        return Err(Am1Error::InvalidInput(
            "the cell has no periodic direction; use the molecular path".into(),
        ));
    }

    let basis = Basis::build(molecule, params)?;
    let nao = basis.nao;
    let neighbors = NeighborList::build(molecule, options.realspace_cutoff);
    // Long-range monopole correction, shared by every k point: it is a real-space, atom-pair
    // quantity with no Bloch phase, so one matrix serves the whole mesh.
    let long_range = {
        let _t = crate::timing::Timer::start("pbc:ewald");
        crate::pbc::hessian::long_range_correction(molecule, params, &basis, &neighbors, options)?
    };
    let delta = long_range.as_ref();
    let translations = cell.image_offsets(options.realspace_cutoff);
    let k_points = options.resolve_kpoints(&cell)?;

    let (core, pairs) = {
        let _t = crate::timing::Timer::start("pbc:core");
        build_realspace_core(
            molecule,
            &basis,
            params,
            &neighbors,
            &translations,
            options.exchange_cutoff,
            options.electric_field,
        )?
    };

    let mut n_elec = 0.0;
    for atom in &molecule.atoms {
        n_elec += params.element(atom.z)?.core_charge;
    }
    n_elec -= options.charge;
    if !(n_elec >= 0.0 && n_elec <= 2.0 * nao as f64) {
        return Err(Am1Error::InvalidInput(format!(
            "charge {} leaves {n_elec} electrons for {nao} orbitals",
            options.charge
        )));
    }

    // Spin channels. Restricted keeps one channel of capacity 2 per orbital; unrestricted
    // keeps two of capacity 1, each with its own electron count and its own Fermi level, which
    // is what fixing the multiplicity means.
    if options.multiplicity == 0 {
        return Err(Am1Error::InvalidInput(
            "the spin multiplicity is 2S + 1, so at least 1".into(),
        ));
    }
    let n_unpaired = (options.multiplicity - 1) as f64;
    let odd = (n_elec - n_elec.round()).abs() < 1.0e-6 && n_elec.round() % 2.0 == 1.0;
    if odd && n_unpaired == 0.0 && !options.allow_odd_electrons {
        return Err(Am1Error::InvalidInput(format!(
            "the cell has an odd number of electrons ({n_elec}), which multiplicity 1 cannot \
             pair. Use multiplicity 2 for a radical, or double the cell; for a metal, whose \
             highest band really is half filled, set `allow_odd_electrons`"
        )));
    }
    let use_uhf = n_unpaired > 0.0 || (options.unrestricted && !odd);
    if use_uhf {
        let rounded = n_elec.round();
        if ((n_elec - n_unpaired) / 2.0).fract().abs() > 1.0e-6 && (rounded - n_elec).abs() < 1.0e-6
        {
            return Err(Am1Error::InvalidInput(format!(
                "electron count {n_elec} is incompatible with multiplicity {} (parity)",
                options.multiplicity
            )));
        }
    }
    let channel_electrons: Vec<f64> = if use_uhf {
        vec![(n_elec + n_unpaired) / 2.0, (n_elec - n_unpaired) / 2.0]
    } else {
        vec![n_elec]
    };
    let channel_capacity = if use_uhf { 1.0 } else { 2.0 };

    // Start from a superposition of atomic densities in the T = 0 block, split between the
    // channels in proportion to their electron counts.
    let mut channels: Vec<RealSpaceBlocks> = Vec::with_capacity(channel_electrons.len());
    for &ne in &channel_electrons {
        let mut d = RealSpaceBlocks::zeros(&translations, nao);
        let share = if n_elec > 0.0 { ne / n_elec } else { 0.0 };
        let origin = d.origin_mut()?;
        for (ia, atom) in molecule.atoms.iter().enumerate() {
            let elem = params.element(atom.z)?;
            let off = basis.atom_offset[ia];
            let n = basis.atom_norb[ia];
            let z = elem.core_charge;
            origin[(off, off)] = z.min(2.0) * share;
            if n == 4 {
                let per_p = (z - z.min(2.0)) / 3.0 * share;
                for k in 1..4 {
                    origin[(off + k, off + k)] = per_p;
                }
            }
        }
        channels.push(d);
    }

    let filling = if options.smearing_ev > 0.0 {
        Filling::Fermi {
            kt: options.smearing_ev,
        }
    } else {
        Filling::Aufbau
    };
    if let Some(extra) = k_terms {
        if extra.len() != k_points.len() {
            return Err(Am1Error::InvalidInput(format!(
                "{} k-resolved extra terms for {} k points",
                extra.len(),
                k_points.len()
            )));
        }
    }
    let cycle = Cycle {
        core: &core,
        pairs: &pairs,
        basis: &basis,
        molecule,
        params,
        long_range: delta,
        k_points: &k_points,
        k_terms,
        electrons: channel_electrons,
        capacity: channel_capacity,
        filling,
    };
    let controls = Controls {
        max_iter: options.max_scf,
        e_tol: options.e_tol,
        p_tol: options.p_tol,
        history: options.diis_history,
        mixing: options.mixing,
        adaptive: options.adaptive,
        check_stability: options.check_stability,
        gentle: false,
    };
    let Outcome {
        state,
        converged,
        iterations,
        fallback,
        stable,
    } = cycle.solve(channels, &controls)?;
    let channels = state.density;
    let electronic = state.electronic;
    let (band_energy, fermi_energy, entropy) =
        (state.band_energy, state.fermi_energy, state.entropy);

    // Total and spin densities.
    let mut density = RealSpaceBlocks::zeros(&translations, nao);
    for ch in &channels {
        for (tot, c) in density.blocks.iter_mut().zip(&ch.blocks) {
            for (t, v) in tot.as_mut_slice().iter_mut().zip(c.as_slice()) {
                *t += *v;
            }
        }
    }
    let spin_density = if use_uhf {
        let mut s = RealSpaceBlocks::zeros(&translations, nao);
        for (sb, (a, b)) in s
            .blocks
            .iter_mut()
            .zip(channels[0].blocks.iter().zip(&channels[1].blocks))
        {
            for ((v, av), bv) in sb
                .as_mut_slice()
                .iter_mut()
                .zip(a.as_slice())
                .zip(b.as_slice())
            {
                *v = *av - *bv;
            }
        }
        Some(s)
    } else {
        None
    };

    let core_ev = crate::repulsion::core_core_energy_with_neighbors(molecule, params, &neighbors)?
        // The field's **nuclear** half. The electronic half is already in `electronic_ev`, having
        // entered through `H_core`; without this the reported energy is not the one whose
        // stationary point the SCF found, and the force would differentiate a different function.
        + match options.electric_field {
            Some(f) => crate::dipole::field_core_energy(molecule, params, f)?,
            None => 0.0,
        };

    // Mulliken charges from the on-site density block.
    let p0 = density.origin()?;
    let mut charges = Vec::with_capacity(molecule.atoms.len());
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let pop: f64 = (0..n).map(|k| p0[(off + k, off + k)]).sum();
        charges.push(elem.core_charge - pop);
    }

    Ok(PbcResult {
        density,
        spin_density,
        unrestricted: use_uhf,
        stable,
        electronic_ev: electronic,
        core_ev,
        total_ev: electronic + core_ev,
        band_energy_ev: band_energy,
        // `−∞` is the "no channel held an electron" sentinel, which a caller should not have to
        // know about; a system with no electrons has no chemical potential and zero is the
        // conventional stand-in.
        fermi_energy_ev: if fermi_energy.is_finite() {
            fermi_energy
        } else {
            0.0
        },
        entropy_ev: entropy,
        charges,
        k_points: k_points.len(),
        iterations,
        converged,
        max_image_overlap: pairs.max_image_overlap,
        fallback,
        charged_cell_warning: charged_cell_warning(
            options.charge,
            cell.n_periodic(),
            options.ewald,
        ),
    })
}

#[cfg(test)]
mod spin_channel_tests {
    use super::*;

    fn blocks(translations: &[ImageOffset], nao: usize, seed: f64) -> RealSpaceBlocks {
        let mut b = RealSpaceBlocks::zeros(translations, nao);
        for (t, block) in b.translations.clone().iter().zip(b.blocks.iter_mut()) {
            let tag = (t.n[0] + 2 * t.n[1] + 3 * t.n[2]) as f64;
            for i in 0..nao {
                for j in 0..nao {
                    block[(i, j)] = ((i * 3 + j * 7) as f64 * seed + tag).sin();
                }
            }
        }
        b
    }

    fn result(total: RealSpaceBlocks, spin: Option<RealSpaceBlocks>) -> PbcResult {
        PbcResult {
            density: total,
            spin_density: spin.clone(),
            unrestricted: spin.is_some(),
            stable: None,
            electronic_ev: 0.0,
            core_ev: 0.0,
            total_ev: 0.0,
            band_energy_ev: 0.0,
            fermi_energy_ev: 0.0,
            entropy_ev: 0.0,
            charges: Vec::new(),
            k_points: 1,
            iterations: 1,
            converged: true,
            max_image_overlap: 0.0,
            charged_cell_warning: None,
            fallback: ScfFallback::default(),
        }
    }

    /// The split has to invert: `P^α + P^β = P` and `P^α − P^β = S`, block by block.
    ///
    /// This is the identity the whole open-shell response rests on, and it is the kind of thing
    /// that is written once and then trusted. It is also asymmetric in a way that invites a slip —
    /// the SCF returns the *total* and the *difference*, not the two channels — so both directions
    /// are checked rather than one.
    #[test]
    fn the_spin_split_inverts_the_total_and_the_difference() {
        let translations = [
            ImageOffset::origin(),
            ImageOffset { n: [1, 0, 0] },
            ImageOffset { n: [-1, 0, 0] },
        ];
        let nao = 5;
        let total = blocks(&translations, nao, 0.31);
        let spin = blocks(&translations, nao, 0.17);
        let scf = result(total.clone(), Some(spin.clone()));

        let (channels, fill) = spin_channel_densities(&scf);
        assert_eq!(channels.len(), 2, "an open shell must give two channels");
        assert_eq!(fill, 1.0, "one unrestricted orbital holds one electron");

        let (alpha, beta) = (&channels[0], &channels[1]);
        let mut worst_sum = 0.0_f64;
        let mut worst_diff = 0.0_f64;
        for t in translations {
            let (a, b) = (alpha.get(t).unwrap(), beta.get(t).unwrap());
            let (p, s) = (total.get(t).unwrap(), spin.get(t).unwrap());
            for i in 0..nao {
                for j in 0..nao {
                    worst_sum = worst_sum.max((a[(i, j)] + b[(i, j)] - p[(i, j)]).abs());
                    worst_diff = worst_diff.max((a[(i, j)] - b[(i, j)] - s[(i, j)]).abs());
                }
            }
        }
        assert!(
            worst_sum < 1.0e-15,
            "Palpha + Pbeta != P by {worst_sum:.3e}"
        );
        assert!(
            worst_diff < 1.0e-15,
            "Palpha - Pbeta != S by {worst_diff:.3e}"
        );
    }

    /// Restricted, one channel carries both spins — and `scale · P^σ` summed over channels has to
    /// be the *same object* either way.
    ///
    /// That equality is what makes forcing UHF on a closed shell reproduce the restricted answer,
    /// and it is a property of the pair `(fill, exchange_scale_for(fill))` rather than of any
    /// particular Fock build. Checked here on the pair itself so the arithmetic is pinned before
    /// anything contracts against it.
    #[test]
    fn the_exchange_weight_and_the_fill_are_consistent() {
        let translations = [ImageOffset::origin()];
        let nao = 4;
        let total = blocks(&translations, nao, 0.29);
        let zero = RealSpaceBlocks::zeros(&translations, nao);

        // Restricted: one channel, the total at half weight, two electrons per orbital.
        let restricted = spin_channel_densities(&result(total.clone(), None));
        assert_eq!(restricted.0.len(), 1);
        assert_eq!(restricted.1, 2.0);
        assert_eq!(exchange_scale_for(restricted.1), 0.5);

        // A closed shell forced through the unrestricted path: zero spin density, so the two
        // channels are each `P/2` at full weight.
        let forced = spin_channel_densities(&result(total.clone(), Some(zero)));
        assert_eq!(forced.1, 1.0);
        assert_eq!(exchange_scale_for(forced.1), 1.0);

        let t = ImageOffset::origin();
        for i in 0..nao {
            for j in 0..nao {
                let restricted_term =
                    exchange_scale_for(restricted.1) * restricted.0[0].get(t).unwrap()[(i, j)];
                let forced_term: f64 = forced
                    .0
                    .iter()
                    .map(|c| exchange_scale_for(forced.1) * c.get(t).unwrap()[(i, j)])
                    .sum::<f64>()
                    / 2.0;
                // `Σ_σ s P^σ` is `2 · 1 · (P/2) = P` unrestricted and `0.5 · P` restricted, so the
                // restricted one is half the unrestricted *sum* — which is the same statement as
                // "the exchange sees `P/2` either way", written where it can be checked.
                assert!(
                    (restricted_term - forced_term).abs() < 1.0e-15,
                    "the exchange sees {restricted_term} restricted and {forced_term} forced-UHF \
                     at ({i},{j})"
                );
            }
        }
    }
}
