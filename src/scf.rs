// SPDX-License-Identifier: GPL-3.0-or-later

//! NDDO SCF driver — restricted (RHF) closed shell and unrestricted (UHF) open shell.
//!
//! Because NDDO assumes an orthonormal AO basis, the working equations are the plain
//! eigenproblem `F C = C ε` (no `S`); overlap enters only the resonance term of `H_core`.
//! The initial density is a **superposition of atomic densities** (`sad_density`) — the
//! exact free-atom density in a minimal valence basis, far better than the bare-core guess —
//! and charge convergence is accelerated with the A-DIIS→CDIIS hybrid on the `[F,P]` commutator.

use crate::basis::Basis;
use crate::constants::{AU_DIPOLE_TO_DEBYE, EV_TO_KCAL};
use crate::error::{Am1Error, Result};
use crate::fock::{build_fock, build_fock_spin_with, build_g_matrix, FockBase, PairLoop};
use crate::hamiltonian::CoreHamiltonian;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Am1Parameters;
use crate::scf_engine::{self, Problem};
use crate::system::Molecule;

pub(crate) use crate::scf_engine::solve_bordered_small;

/// Choice of SCF reference (spin treatment) — restricted vs unrestricted.
///
/// This is orthogonal to [`Am1Options::multiplicity`]: the multiplicity fixes the α/β electron
/// counts, while the reference chooses how the orbitals are solved. A closed-shell singlet can
/// therefore be run **either** restricted (RHF, the usual choice) **or** unrestricted (UHF, e.g.
/// as the starting point for a broken-symmetry singlet).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfReference {
    /// RHF for a closed shell (equal α/β counts), UHF otherwise. The default; preserves the
    /// historical behavior.
    Auto,
    /// Restricted Hartree–Fock: doubly-occupied spatial orbitals. Requires a closed shell
    /// (equal α/β counts); an open-shell request is rejected (no ROHF).
    Restricted,
    /// Unrestricted Hartree–Fock: independent α/β orbitals, used even for a singlet.
    Unrestricted,
}

/// SCF charge-convergence accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfAccelerator {
    /// No extrapolation (plain iteration).
    None,
    /// Pulay CDIIS on the `[F,P]` commutator throughout.
    Cdiis,
    /// **A-DIIS** (Hu & Yang, *J. Chem. Phys.* **132**, 054109 (2010)) while far from
    /// convergence, switching to CDIIS once the commutator error drops below a threshold —
    /// the robust hybrid recommended for hard cases (radicals, small gaps, poor guesses).
    AdiisCdiis,
}

#[derive(Clone, Debug)]
pub struct Am1Options {
    /// Iteration cap for the coupled-perturbed (CPHF) solve behind an analytic Hessian.
    ///
    /// Was a private constant through 0.2.2, so a system whose response needed more passes had no
    /// way to ask for them short of editing the crate. The response solve is a separate fixed
    /// point from the SCF -- it converges at its own rate and fails for its own reasons -- so it
    /// gets its own limit rather than sharing [`Self::max_scf`].
    pub cphf_max_iter: usize,
    /// Convergence threshold on the CPHF fixed-point residual.
    ///
    /// A response cannot be converged past the density it is the derivative of, so tightening this
    /// below the SCF's own accuracy asks for precision that is not there -- the same trap
    /// `pbc::dfpt::DfptOptions::cpscf_tol` documents, where a default three orders inside `p_tol`
    /// was refusing converged answers.
    pub cphf_tol: f64,
    pub charge: f64,
    pub multiplicity: usize,
    /// Restricted vs unrestricted reference (see [`ScfReference`]). Default [`ScfReference::Auto`].
    pub reference: ScfReference,
    pub max_scf: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    /// Legacy flag: `false` forces [`ScfAccelerator::None`] regardless of `accelerator`.
    pub use_diis: bool,
    pub accelerator: ScfAccelerator,
    /// Commutator-error norm below which the ADIIS→CDIIS hybrid switches to CDIIS.
    pub adiis_switch: f64,
    /// Real-space cutoff (Bohr) for periodic image sums. Ignored for a molecule, where every
    /// pair is kept regardless — the NDDO two-centre integrals decay as `1/R`, so screening
    /// them by distance changes the answer rather than saving work that did not matter.
    ///
    /// Under a cell this truncation *is* an approximation: the same `1/R` tail makes the sum
    /// only conditionally convergent, so the result must be checked against the cutoff until
    /// the Ewald treatment replaces it.
    pub realspace_cutoff: f64,
    /// Sum the long-range monopole electrostatics by **Ewald summation** rather than by the
    /// real-space cutoff.
    ///
    /// Default `true`: a three-dimensional sum for a crystal, a two-dimensional one for a slab, a
    /// one-dimensional one for a chain. A molecule has no lattice sum to correct.
    ///
    /// This is what makes a **charged** cell meaningful. Without it the monopole sum
    /// `Σ_T Q²/|T|` diverges: a +1 water cell in an 8 Å cube measured −331 eV at a 20 Bohr
    /// cutoff and +72 eV at 130 Bohr. With it the energy is cutoff-independent, under the
    /// tin-foil boundary condition that a neutralizing background implies.
    ///
    /// The `R⁻³` part of the Klopman–Ohno kernel diverges separately and more weakly; that is
    /// [`Self::klopman_ohno_tail`], which is a different switch because it is a different sum.
    pub ewald: bool,
    /// Add the analytic **Klopman–Ohno `R⁻³` tail** beyond the pair list. Default `true`.
    ///
    /// [`Self::ewald`] corrects the `1/R` channel exactly. But the pair list summed the full NDDO
    /// kernel `γ_η(R) = e²/√(R² + η²)`, and `γ_η − 1/R = −η²/(2R³) + …` was left truncated —
    /// `Σ_T |T|⁻³` diverges logarithmically in three dimensions, so the total energy drifted with
    /// [`Self::realspace_cutoff`] and converged to nothing. `false` restores the 0.2.1 behaviour.
    ///
    /// The counterpart of [`crate::pbc::PbcOptions::klopman_ohno_tail`], and it has to be set the
    /// same way: the two paths are checked against each other at Γ (`tests/pbc_hessian.rs`), and
    /// leaving one tailed and the other not put the analytic Hessian 2.1e-3 eV/Bohr² from its
    /// finite difference.
    ///
    /// See `src/pbc/tail.rs` — which is `pub(crate)`, so the
    /// derivation is in the source rather than the API docs.
    pub klopman_ohno_tail: bool,
    /// Distance (Bohr) beyond which an **image** pair's exchange contribution is dropped.
    /// `None` keeps all of it, which is right for a molecule and wrong for a periodic cell.
    ///
    /// See [`crate::hamiltonian::PairIntegral::exchange_scale`]: NDDO's two-centre exchange
    /// integral decays as `1/R` and is finite only because the density matrix element it
    /// contracts against decays. At Γ-only sampling that element does not decay, so the image
    /// sum diverges. This is an explicit approximation standing in for the k-point sampling
    /// that would make the density matrix decay on its own.
    pub exchange_cutoff: Option<f64>,
    /// Never let the exchange reach past half the distance over which the sampled density matrix
    /// repeats (default on). Ignored for a molecule.
    ///
    /// NDDO's two-centre exchange integral decays only as `1/R`, and a density matrix sampled on
    /// `N` k points repeats every `N` cells instead of decaying, so beyond that distance the same
    /// element is counted again. The error is not small: one water molecule in a 6 angstrom cube
    /// at Γ came out 138 eV too low before this limit existed. The limit is
    /// `min(exchange_cutoff, L/2)` with `L` the shortest repeat; a mesh whose limit would cut
    /// through a chemical bond is refused with an error naming the k-points needed.
    ///
    /// Forces, stresses and response properties are derivatives **at the resulting cutoff**. The
    /// optimizers settle it once, at the starting cell, and keep it for the whole relaxation.
    ///
    /// Turn this off only to study the unlimited sum.
    pub limit_exchange_to_mesh: bool,
    /// Separation (Bohr), 12 or more, beyond which a pair interacts through its **monopoles** only.
    ///
    /// `None` (the default) keeps every pair exact, which is what every result in this crate
    /// was validated against. Setting it is an explicit accuracy-for-speed trade: such a pair has
    /// no dipoles and quadrupoles, no exchange, no resonance and no short-range repulsion. At 12
    /// Bohr that is some 0.001 to 0.01 eV per molecule, and the energy makes a step of that order
    /// or less when a pair crosses the cutoff, so a relaxation can end at one, reported as not
    /// converged. See [`crate::farfield`].
    ///
    /// The reason it helps is that the all-pairs Fock build is the measured bottleneck of a
    /// large run -- 62 % of a 1029-atom divide-and-conquer calculation -- and a monopole pair
    /// costs about a hundredth of a full block.
    pub multipole_cutoff: Option<f64>,
    /// Uniform external **electric field**, in eV per (e·Bohr), or `None` for no field.
    ///
    /// The energy becomes `E(F) = E₀ − μ·F` with `μ` this model's own dipole; see
    /// [`crate::dipole`] for the operator and the full sign convention. The gradient and the
    /// analytic Hessian both account for it: the force on atom `a` gains `+Q_a F`, and because
    /// the dipole operator is *linear* in the nuclear positions the field contributes nothing to
    /// the fixed-density second derivative — it reaches the Hessian only through the CPHF
    /// response.
    ///
    /// Under a cell the field must be orthogonal to every lattice vector: `F·R` is unbounded along a
    /// periodic direction, and a component along one is an error. The periodic analogue is the clamped-ion field
    /// response behind [`crate::pbc::dielectric_tensor`].
    pub electric_field: Option<Vec3>,
    /// Verify that the converged state is a **minimum** with respect to orbital rotations, and
    /// descend further if it is not. Default `true`.
    ///
    /// Without this an SCF reports whatever stationary point its iteration found, and for
    /// everyday molecules — pyrrole, C₂F₄, planar CH₃ — that was an excited state 100 kcal/mol
    /// or more above the ground state, reported as converged. The check costs a handful of extra
    /// Fock builds; see [`Am1Result::stable`] for what it found. `false` restores the bare
    /// iteration, for a caller that wants a particular stationary point.
    pub check_stability: bool,
}

impl Am1Options {
    fn controls(&self) -> scf_engine::Controls {
        scf_engine::Controls {
            max_iter: self.max_scf,
            e_tol: self.e_tol,
            p_tol: self.p_tol,
            accelerator: if self.use_diis {
                self.accelerator
            } else {
                ScfAccelerator::None
            },
            adiis_switch: self.adiis_switch,
            check_stability: self.check_stability,
        }
    }

    /// Reject option values no calculation can be run with, before any work is done.
    ///
    /// Spelled as "is it in range" rather than "is it out of range", because every comparison
    /// with NaN is false: a NaN charge used to pass the integer test, round to zero electrons and
    /// come back as a converged energy.
    pub(crate) fn validate(&self) -> Result<()> {
        let positive = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(Am1Error::InvalidInput(format!(
                    "{name} must be a positive, finite number, got {v}"
                )))
            }
        };
        positive("e_tol", self.e_tol)?;
        positive("p_tol", self.p_tol)?;
        positive("cphf_tol", self.cphf_tol)?;
        positive("realspace_cutoff", self.realspace_cutoff)?;
        if let Some(c) = self.exchange_cutoff {
            positive("exchange_cutoff", c)?;
        }
        if let Some(c) = self.multipole_cutoff {
            positive("multipole_cutoff", c)?;
            if c < crate::farfield::SHORTEST_CUTOFF {
                return Err(Am1Error::InvalidInput(format!(
                    "multipole_cutoff must be at least {} Bohr, got {c}: a pair beyond it is left \
                     with nothing but its monopoles, so closer in it would lose its bond",
                    crate::farfield::SHORTEST_CUTOFF
                )));
            }
        }
        if let Some(f) = self.electric_field {
            if !f.to_array().iter().all(|v| v.is_finite()) {
                return Err(Am1Error::InvalidInput(
                    "the electric field must be finite".to_string(),
                ));
            }
        }
        if self.max_scf == 0 {
            return Err(Am1Error::InvalidInput(
                "max_scf must be at least 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// The electrons of a calculation, resolved from the molecule and the options once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ElectronCount {
    pub charge: f64,
    pub multiplicity: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
}

fn center_of_mass(molecule: &Molecule) -> Result<Vec3> {
    let (mut sum, mut mass) = (Vec3::zero(), 0.0);
    for atom in &molecule.atoms {
        let m = crate::data_tables::atomic_mass(atom.z)?;
        sum += atom.position * m;
        mass += m;
    }
    Ok(sum / mass)
}

/// Reconcile the charge and multiplicity a [`Molecule`] carries with the ones the options ask
/// for.
///
/// Both types have the fields, and until 1.0 only the options' were read: a molecule built with
/// `Molecule::from_xyz_str(text, 1.0)` ran neutral without a word. The options keep their
/// meaning; a value left at its default (0, singlet) now defers to the molecule, and two
/// different explicit values are an error, because no choice between them is safe.
pub(crate) fn resolve_charge_state(
    molecule: &Molecule,
    charge: f64,
    multiplicity: usize,
) -> Result<(f64, usize)> {
    for q in [charge, molecule.charge] {
        if !q.is_finite() {
            return Err(Am1Error::InvalidInput(format!(
                "the total charge must be finite, got {q}"
            )));
        }
    }
    let q = match (charge != 0.0, molecule.charge != 0.0) {
        (true, true) if (charge - molecule.charge).abs() > 1.0e-9 => {
            return Err(Am1Error::InvalidInput(format!(
                "the options ask for charge {charge} but the molecule carries charge {}",
                molecule.charge
            )))
        }
        (false, true) => molecule.charge,
        _ => charge,
    };
    let m = match (multiplicity != 1, molecule.multiplicity != 1) {
        (true, true) if multiplicity != molecule.multiplicity => {
            return Err(Am1Error::InvalidInput(format!(
                "the options ask for multiplicity {multiplicity} but the molecule carries \
                 multiplicity {}",
                molecule.multiplicity
            )))
        }
        (false, true) => molecule.multiplicity,
        _ => multiplicity,
    };
    if m < 1 {
        return Err(Am1Error::InvalidInput(
            "multiplicity must be >= 1".to_string(),
        ));
    }
    Ok((q, m))
}

/// Count α and β electrons and check that they exist and fit in `nao` orbitals.
pub(crate) fn count_electrons(
    molecule: &Molecule,
    params: &Am1Parameters,
    nao: usize,
    charge: f64,
    multiplicity: usize,
) -> Result<ElectronCount> {
    let (charge, multiplicity) = resolve_charge_state(molecule, charge, multiplicity)?;
    let mut n_elec = -charge;
    for atom in &molecule.atoms {
        n_elec += params.element(atom.z)?.core_charge;
    }
    let rounded = n_elec.round();
    if (n_elec - rounded).abs() > 1.0e-6 || rounded < 0.0 {
        return Err(Am1Error::InvalidInput(format!(
            "invalid electron count {n_elec} (total charge {charge})"
        )));
    }
    // `rounded` is finite and non-negative; anything beyond the basis capacity is refused before
    // it is converted, so the casts below cannot saturate or wrap.
    let capacity = 2 * nao;
    if rounded > capacity as f64 {
        return Err(Am1Error::InvalidInput(format!(
            "{rounded} electrons exceed the basis capacity of {capacity} (total charge {charge})"
        )));
    }
    let n = rounded as usize;
    let unpaired = multiplicity - 1;
    if unpaired > n || (n - unpaired) % 2 != 0 {
        return Err(Am1Error::InvalidInput(format!(
            "electron count {n} is incompatible with multiplicity {multiplicity} (need same parity)"
        )));
    }
    let (n_alpha, n_beta) = ((n + unpaired) / 2, (n - unpaired) / 2);
    if n_alpha > nao {
        return Err(Am1Error::InvalidInput(format!(
            "multiplicity {multiplicity} puts {n_alpha} alpha electrons in a basis of {nao} orbitals"
        )));
    }
    Ok(ElectronCount {
        charge,
        multiplicity,
        n_alpha,
        n_beta,
    })
}

impl Am1Options {
    /// The subset of these options the core Hamiltonian build needs.
    ///
    /// One conversion, so that a path which builds `H_core` for itself — the Hessian, the
    /// divide-and-conquer driver — cannot quietly disagree with the SCF about which corrections
    /// are switched on. Getting that wrong is invisible: the calculation runs and returns a
    /// number from a slightly different Hamiltonian.
    pub fn core_build(&self) -> crate::hamiltonian::CoreBuildOptions {
        crate::hamiltonian::CoreBuildOptions {
            exchange_cutoff: self.exchange_cutoff,
            use_ewald: self.ewald,
            klopman_ohno_tail: self.klopman_ohno_tail.then_some(self.realspace_cutoff),
            multipole_cutoff: self.multipole_cutoff,
            electric_field: self.electric_field,
        }
    }
}

impl Default for Am1Options {
    fn default() -> Self {
        Self {
            // The values these were as private constants; see the field docs.
            cphf_max_iter: 100,
            cphf_tol: 1.0e-9,
            charge: 0.0,
            multiplicity: 1,
            reference: ScfReference::Auto,
            max_scf: 200,
            e_tol: 1.0e-8,
            p_tol: 1.0e-7,
            use_diis: true,
            accelerator: ScfAccelerator::AdiisCdiis,
            adiis_switch: 0.1,
            realspace_cutoff: 40.0,
            ewald: true,
            klopman_ohno_tail: true,
            exchange_cutoff: None,
            limit_exchange_to_mesh: true,
            multipole_cutoff: None,
            electric_field: None,
            check_stability: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Am1Result {
    pub density: Matrix,
    /// Spin density `P_α − P_β` (open-shell UHF only; `None` for RHF).
    pub spin_density: Option<Matrix>,
    /// Orbital energies (eV). For UHF these are the **α** channel; see [`Am1Result::beta`].
    pub mo_energies: Vec<f64>,
    /// MO coefficients, columns are orbitals. For UHF these are the **α** channel.
    pub mo_coeff: Matrix,
    /// Number of occupied orbitals — doubly occupied for RHF, α-occupied for UHF.
    pub n_occ: usize,
    /// The **β** spin channel, present only for an unrestricted run.
    ///
    /// UHF solves two eigenproblems; before 0.2.1 only the α one survived into the result, so a
    /// spin-polarized wavefunction could not be written out and the β frontier orbitals could
    /// not be reported at all.
    pub beta: Option<BetaOrbitals>,
    pub electronic_ev: f64,
    pub core_ev: f64,
    /// The **nuclear** half of the external-field interaction, `−F · Σ_a Z_a R_a`, in eV; zero
    /// without a field.
    ///
    /// Only the nuclear half, because the electronic half `+Tr[P h^F]` is already inside
    /// `electronic_ev` — it enters through `H_core`, which is where the field operator is added.
    /// Reporting it separately is what makes `total_ev = electronic_ev + core_ev +
    /// field_nuclear_ev` add up without the field term being invisible.
    pub field_nuclear_ev: f64,
    pub total_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub charges: Vec<f64>,
    /// The dipole moment, Debye. That of an ion depends on the point it is taken about, which is
    /// its center of mass, as in MOPAC. (An external field acts on the ion where it stands: the
    /// derivative of its energy is the moment about the coordinate origin.)
    pub dipole_debye: Vec3,
    pub dipole_magnitude: f64,
    pub homo_ev: Option<f64>,
    pub lumo_ev: Option<f64>,
    /// β-channel frontier orbital energies (eV), for an unrestricted run only.
    pub homo_beta_ev: Option<f64>,
    pub lumo_beta_ev: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    /// True when the UHF (open-shell) path was used.
    pub unrestricted: bool,
    /// Whether the state is a minimum with respect to orbital rotations: `Some(true)` checked and
    /// stable, `Some(false)` a lower state exists that the solver could not reach, `None` not
    /// checked ([`Am1Options::check_stability`] off).
    pub stable: Option<bool>,
}

pub struct Am1Calculator {
    pub params: Am1Parameters,
    pub options: Am1Options,
}

impl Am1Calculator {
    pub fn new(params: Am1Parameters) -> Self {
        Self {
            params,
            options: Am1Options::default(),
        }
    }
    pub fn with_options(params: Am1Parameters, options: Am1Options) -> Self {
        Self { params, options }
    }
    pub fn calculate(&self, molecule: &Molecule) -> Result<Am1Result> {
        run_am1(molecule, &self.params, &self.options)
    }
}

struct ScfState {
    density: Matrix,
    spin_density: Option<Matrix>,
    mo_energies: Vec<f64>,
    mo_coeff: Matrix,
    n_occ: usize,
    /// The β channel, for an unrestricted run. `None` for RHF, where the two channels coincide.
    beta: Option<BetaOrbitals>,
    electronic_ev: f64,
    converged: bool,
    iterations: usize,
    unrestricted: bool,
    /// The commutator norm `‖[F, P]‖` the last iteration reached.
    ///
    /// Carried out so that a non-convergence can report the residual it actually got to. It used
    /// to report `f64::NAN` — a hardcoded placeholder, not a measurement — which read as an
    /// overflow and sent at least one investigation down the wrong path.
    residual: f64,
    stable: Option<bool>,
}

/// The β spin channel's orbitals.
///
/// UHF solves two eigenproblems and used to return only the α one, so a spin-polarized
/// wavefunction could not be written out, a β HOMO could not be reported, and the β orbital
/// energies — which are what a spin-polarized ionization potential needs — were simply gone.
#[derive(Clone, Debug)]
pub struct BetaOrbitals {
    pub energies: Vec<f64>,
    pub coeff: Matrix,
    pub n_occ: usize,
}

pub fn run_am1(
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
) -> Result<Am1Result> {
    run_am1_from(None, molecule, params, options)
}

/// [`run_am1`], or the state that the one `near` turns into when the atoms move a little. That one is
/// followed downhill if it is no minimum any more, but no other is looked for unless it is lost.
pub(crate) fn run_am1_from(
    near: Option<&Am1Result>,
    molecule: &Molecule,
    params: &Am1Parameters,
    options: &Am1Options,
) -> Result<Am1Result> {
    let prepared = options.prepared(molecule)?;
    let (molecule, options) = (&prepared.0, &prepared.1);
    crate::linalg::enable_parallelism();
    // One pair list serves both the core Hamiltonian and the core-core repulsion. For a
    // molecule it is every pair; for a periodic cell it is every pair within the real-space
    // cutoff, including an atom with its own images, and the assembly below is then the
    // Gamma-point Bloch sum because e^{ik·T} = 1 at k = 0.
    let neighbors = crate::neighbors::NeighborList::build_screened(
        molecule,
        options.realspace_cutoff,
        options.multipole_cutoff,
    );
    let (basis, core) = {
        let _t = crate::timing::Timer::start("basis+core");
        let basis = Basis::build(molecule, params)?;
        let core = crate::hamiltonian::build_core_with_neighbors(
            molecule,
            &basis,
            params,
            &neighbors,
            options.core_build(),
        )?;
        (basis, core)
    };

    let ElectronCount {
        n_alpha,
        n_beta,
        multiplicity,
        ..
    } = count_electrons(
        molecule,
        params,
        basis.nao,
        options.charge,
        options.multiplicity,
    )?;
    let closed_shell = n_alpha == n_beta;

    // The reference (restricted/unrestricted) is chosen independently of the multiplicity:
    // `Auto` keeps the historical rule (RHF closed shell, UHF open shell); `Restricted` demands
    // a closed shell (no ROHF here); `Unrestricted` runs UHF even for a singlet.
    let use_uhf = match options.reference {
        ScfReference::Auto => !closed_shell,
        ScfReference::Unrestricted => true,
        ScfReference::Restricted => {
            if !closed_shell {
                return Err(Am1Error::InvalidInput(format!(
                    "restricted (RHF) reference requires a closed shell, but multiplicity {} \
                     gives {n_alpha} alpha and {n_beta} beta electrons; use the unrestricted (UHF) \
                     reference for open-shell systems",
                    multiplicity
                )));
            }
            false
        }
    };

    let state = if !use_uhf {
        let near = near
            .filter(|s| !s.unrestricted)
            .map(|s| vec![s.density.clone()]);
        rhf(molecule, &basis, params, &core, n_alpha, options, near)?
    } else {
        let near = near.and_then(|s| Some(spin_channels(&s.density, s.spin_density.as_ref()?)));
        let n = [n_alpha, n_beta];
        uhf(molecule, &basis, params, &core, n, options, near)?
    };

    let core_ev = crate::repulsion::core_core_energy_with_neighbors(molecule, params, &neighbors)?;
    // The field's nuclear half. Its electronic half rode in through `H_core`, so this is all
    // that is left to add. See `crate::dipole` for the sign convention.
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
    let heat_of_formation_kcal = (total_ev - e_isol_sum + eheat_sum) * EV_TO_KCAL;

    if !state.converged {
        return Err(Am1Error::ScfNotConverged {
            iterations: state.iterations,
            error: state.residual,
        });
    }

    // Mulliken net charges from the total density.
    let mut charges = vec![0.0; molecule.atoms.len()];
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let mut pop = 0.0;
        for mu in 0..n {
            pop += state.density[(off + mu, off + mu)];
        }
        charges[ia] = params.element(atom.z)?.core_charge - pop;
    }

    // Dipole: point-charge term + s–p hybrid polarization (both in e·Bohr).
    let mut dip = Vec3::zero();
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        dip += atom.position * charges[ia];
        let elem = params.element(atom.z)?;
        if elem.has_p() {
            let off = basis.atom_offset[ia];
            let hyb = -2.0 * elem.dd;
            dip += Vec3::new(
                hyb * state.density[(off, off + 1)],
                hyb * state.density[(off, off + 2)],
                hyb * state.density[(off, off + 3)],
            );
        }
    }
    if molecule.cell.is_none_or(|c| c.n_periodic() == 0) {
        dip -= center_of_mass(molecule)? * charges.iter().sum::<f64>().round();
    }
    let dipole_debye = dip * AU_DIPOLE_TO_DEBYE;
    let dipole_magnitude = dipole_debye.norm();

    let nao = basis.nao;
    let homo_ev = (state.n_occ >= 1).then(|| state.mo_energies[state.n_occ - 1]);
    let lumo_ev = (state.n_occ < nao).then(|| state.mo_energies[state.n_occ]);
    let (homo_beta_ev, lumo_beta_ev) = match &state.beta {
        Some(b) => (
            (b.n_occ >= 1).then(|| b.energies[b.n_occ - 1]),
            (b.n_occ < nao).then(|| b.energies[b.n_occ]),
        ),
        None => (None, None),
    };

    // No `timing::report` here. Reporting clears the accumulator, so a library function that
    // reported would truncate the measurement at its own boundary — profiling a gradient printed
    // only the SCF phases for exactly that reason. The top-level caller reports; see
    // `crate::timing`.

    Ok(Am1Result {
        density: state.density,
        spin_density: state.spin_density,
        mo_energies: state.mo_energies,
        mo_coeff: state.mo_coeff,
        n_occ: state.n_occ,
        beta: state.beta,
        electronic_ev: state.electronic_ev,
        core_ev,
        field_nuclear_ev,
        total_ev,
        heat_of_formation_kcal,
        charges,
        dipole_debye,
        dipole_magnitude,
        homo_ev,
        lumo_ev,
        homo_beta_ev,
        lumo_beta_ev,
        iterations: state.iterations,
        converged: state.converged,
        unrestricted: state.unrestricted,
        stable: state.stable,
    })
}

/// **Superposition of Atomic Densities (SAD)** initial guess: a block-diagonal density built
/// from each atom's spherically-averaged neutral valence configuration `s^{min(2,Zv)} p^{…}`.
/// In a minimal valence NDDO basis a free atom's density *is* diagonal (spherical symmetry), so
/// this superposition is the exact isolated-atom density and a far better SCF start than the
/// bare core (zero-density) guess — fewer iterations, more robust for larger systems.
pub(crate) fn sad_density(
    molecule: &Molecule,
    basis: &Basis,
    params: &Am1Parameters,
) -> Result<Matrix> {
    let nao = basis.nao;
    let mut p = Matrix::zeros(nao, nao);
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let zv = elem.core_charge;
        let n_s = zv.min(2.0); // s shell fills first (up to 2)
        let n_p = (zv - n_s).max(0.0); // remaining valence electrons in the p shell
        p[(off, off)] = n_s;
        if n == 4 {
            let per_p = n_p / 3.0; // spherically averaged over px, py, pz
            for k in 1..4 {
                p[(off + k, off + k)] = per_p;
            }
        }
    }
    Ok(p)
}

/// The densities, one per channel, of the state [`run_am1`] finds with this Hamiltonian.
pub(crate) fn ground_state(
    molecule: &Molecule,
    basis: &Basis,
    params: &Am1Parameters,
    core: &CoreHamiltonian,
    n_occ: Vec<usize>,
    options: &Am1Options,
) -> Result<Vec<Matrix>> {
    match n_occ[..] {
        [n] => Ok(vec![
            rhf(molecule, basis, params, core, n, options, None)?.density,
        ]),
        [a, b] => {
            let s = uhf(molecule, basis, params, core, [a, b], options, None)?;
            let spin = s
                .spin_density
                .unwrap_or_else(|| Matrix::zeros(basis.nao, basis.nao));
            Ok(spin_channels(&s.density, &spin))
        }
        _ => unreachable!("one channel or two"),
    }
}

/// The densities of the two spins from their sum and their difference.
fn spin_channels(total: &Matrix, spin: &Matrix) -> Vec<Matrix> {
    let half = |sign: f64| {
        let mut p = sum(total, spin, sign);
        for v in p.as_mut_slice() {
            *v *= 0.5;
        }
        p
    };
    vec![half(1.0), half(-1.0)]
}

/// RHF: one channel holding the total density.
fn rhf(
    molecule: &Molecule,
    basis: &Basis,
    params: &Am1Parameters,
    core: &CoreHamiltonian,
    n_occ: usize,
    options: &Am1Options,
    near: Option<Vec<Matrix>>,
) -> Result<ScfState> {
    let guess = vec![sad_density(molecule, basis, params)?];
    let scrambler = crate::scramble::Scrambler::new(molecule, basis);
    let problem = Problem {
        scrambler: &scrambler,
        nao: basis.nao,
        n_occ: vec![n_occ],
        weight: 2.0,
        h_core: &core.h_core,
        fock: &|p| Ok(vec![build_fock(molecule, basis, params, core, &p[0])?]),
        response: &|p| {
            Ok(vec![build_g_matrix(
                molecule,
                basis,
                params,
                core,
                &p[0],
                PairLoop::Parallel,
            )?])
        },
        energy_offset: &|p| {
            crate::fock::long_range_energy_term(molecule, basis, params, core, &p[0])
        },
    };
    let mut s = scf_engine::solve_near(&problem, near, guess, &options.controls())?;
    Ok(ScfState {
        density: s.densities.remove(0),
        spin_density: None,
        mo_energies: s.energies.remove(0),
        mo_coeff: s.coeff.remove(0),
        n_occ,
        beta: None,
        electronic_ev: s.energy,
        converged: s.converged,
        iterations: s.iterations,
        unrestricted: false,
        residual: s.residual,
        stable: s.stable,
    })
}

fn sum(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
    let mut out = a.clone();
    for (x, y) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *x += sign * y;
    }
    out
}

/// UHF: the α and β densities as two channels.
fn uhf(
    molecule: &Molecule,
    basis: &Basis,
    params: &Am1Parameters,
    core: &CoreHamiltonian,
    n_occ: [usize; 2],
    options: &Am1Options,
    near: Option<Vec<Matrix>>,
) -> Result<ScfState> {
    // The atomic superposition split by spin population. For a singlet the two halves are equal
    // and stay equal through every iteration; it is the stability analysis that finds a
    // broken-symmetry solution when one lies lower.
    let sad = sad_density(molecule, basis, params)?;
    let n_tot = (n_occ[0] + n_occ[1]).max(1) as f64;
    let guess = n_occ
        .iter()
        .map(|&n| {
            let mut p = sad.clone();
            for v in p.as_mut_slice() {
                *v *= n as f64 / n_tot;
            }
            p
        })
        .collect();
    let two_electron = |p: &[Matrix], base: FockBase| -> Result<Vec<Matrix>> {
        let total = sum(&p[0], &p[1], 1.0);
        p.iter()
            .map(|spin| {
                build_fock_spin_with(
                    molecule,
                    basis,
                    params,
                    core,
                    &total,
                    spin,
                    1.0,
                    base,
                    PairLoop::Parallel,
                )
            })
            .collect()
    };
    let scrambler = crate::scramble::Scrambler::new(molecule, basis);
    let problem = Problem {
        scrambler: &scrambler,
        nao: basis.nao,
        n_occ: n_occ.to_vec(),
        weight: 1.0,
        h_core: &core.h_core,
        fock: &|p| two_electron(p, FockBase::CoreHamiltonian),
        response: &|p| two_electron(p, FockBase::Zero),
        energy_offset: &|p| {
            let total = sum(&p[0], &p[1], 1.0);
            crate::fock::long_range_energy_term(molecule, basis, params, core, &total)
        },
    };
    let mut s = scf_engine::solve_near(&problem, near, guess, &options.controls())?;
    Ok(ScfState {
        density: sum(&s.densities[0], &s.densities[1], 1.0),
        spin_density: Some(sum(&s.densities[0], &s.densities[1], -1.0)),
        mo_energies: s.energies.remove(0),
        mo_coeff: s.coeff.remove(0),
        n_occ: n_occ[0],
        beta: Some(BetaOrbitals {
            energies: s.energies.remove(0),
            coeff: s.coeff.remove(0),
            n_occ: n_occ[1],
        }),
        electronic_ev: s.energy,
        converged: s.converged,
        iterations: s.iterations,
        unrestricted: true,
        residual: s.residual,
        stable: s.stable,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(xyz: &str, charge: f64) -> Am1Result {
        let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
        let params = Am1Parameters::standard().unwrap();
        run_am1(&mol, &params, &Am1Options::default()).unwrap()
    }

    fn run_mult(xyz: &str, charge: f64, mult: usize) -> Am1Result {
        let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let opts = Am1Options {
            charge,
            multiplicity: mult,
            ..Am1Options::default()
        };
        run_am1(&mol, &params, &opts).unwrap()
    }

    #[test]
    fn water_heat_of_formation() {
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let r = run(xyz, 0.0);
        eprintln!(
            "H2O: dHf={:.3} kcal/mol  elec={:.4} eV core={:.4} eV  dipole={:.3} D  charges={:?}  iters={}",
            r.heat_of_formation_kcal, r.electronic_ev, r.core_ev, r.dipole_magnitude, r.charges, r.iterations
        );
        assert!(r.converged);
        assert!((r.heat_of_formation_kcal - (-59.24)).abs() < 0.5);
        assert!((r.dipole_magnitude - 1.86).abs() < 0.15);
        let qsum: f64 = r.charges.iter().sum();
        assert!(qsum.abs() < 1e-6);
        assert!(r.charges[0] < 0.0 && r.charges[1] > 0.0);
    }

    #[test]
    fn water_without_extrapolation() {
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let opts = Am1Options {
            use_diis: false,
            max_scf: 500,
            ..Am1Options::default()
        };
        let r = run_am1(&mol, &params, &opts).unwrap();
        assert!(r.converged);
        let usual = run(xyz, 0.0).heat_of_formation_kcal;
        assert!((r.heat_of_formation_kcal - usual).abs() < 1.0e-6);
    }

    #[test]
    fn methane_heat_of_formation() {
        let xyz = "5\nmethane\nC 0.0000 0.0000 0.0000\nH 0.6276 0.6276 0.6276\nH -0.6276 -0.6276 0.6276\nH -0.6276 0.6276 -0.6276\nH 0.6276 -0.6276 -0.6276\n";
        let r = run(xyz, 0.0);
        eprintln!(
            "CH4: dHf={:.3} kcal/mol dipole={:.3} D iters={}",
            r.heat_of_formation_kcal, r.dipole_magnitude, r.iterations
        );
        assert!(r.converged);
    }

    #[test]
    fn accelerators_agree_on_energy() {
        // A-DIIS→CDIIS, plain CDIIS, and no acceleration must reach the same converged
        // energy (same SCF fixed point); the hybrid should not need more iterations.
        let xyz =
            "4\nformaldehyde\nC 0.0 0.0 0.0\nO 0.0 0.0 1.21\nH 0.94 0.0 -0.54\nH -0.94 0.0 -0.54\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let run = |acc: ScfAccelerator| {
            let opts = Am1Options {
                accelerator: acc,
                ..Am1Options::default()
            };
            run_am1(&mol, &params, &opts).unwrap()
        };
        let hybrid = run(ScfAccelerator::AdiisCdiis);
        let cdiis = run(ScfAccelerator::Cdiis);
        let none = run(ScfAccelerator::None);
        eprintln!(
            "iters: hybrid={} cdiis={} none={}  E(hybrid)={:.6}",
            hybrid.iterations, cdiis.iterations, none.iterations, hybrid.total_ev
        );
        assert!((hybrid.total_ev - cdiis.total_ev).abs() < 1e-6);
        assert!((hybrid.total_ev - none.total_ev).abs() < 1e-6);
        // Both accelerated paths should be far faster than plain iteration.
        assert!(hybrid.iterations < none.iterations);
    }

    #[test]
    fn methyl_radical_uhf() {
        // Planar CH3 radical (doublet): UHF must converge, be open-shell, and carry net spin.
        let xyz = "4\nmethyl\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.9344 0.0\nH -0.5395 -0.9344 0.0\n";
        let r = run_mult(xyz, 0.0, 2);
        eprintln!(
            "CH3.: dHf={:.3} kcal/mol unrestricted={} iters={}",
            r.heat_of_formation_kcal, r.unrestricted, r.iterations
        );
        assert!(r.converged);
        assert!(r.unrestricted);
        // Total spin population (∫ P_α − P_β) should be ≈ 1 unpaired electron.
        let spin = r.spin_density.as_ref().unwrap();
        let n_spin: f64 = (0..spin.rows).map(|i| spin[(i, i)]).sum();
        assert!((n_spin - 1.0).abs() < 1e-6, "net spin {n_spin}");
        // Published AM1 ΔHf(CH3·) ≈ +32 kcal/mol.
        assert!((r.heat_of_formation_kcal - 32.0).abs() < 6.0);
    }

    #[test]
    fn forced_uhf_singlet_matches_rhf() {
        // A closed-shell singlet run as UHF must take the unrestricted path yet converge to the
        // RHF energy (a symmetric guess yields zero spin density).
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let rhf = run_am1(&mol, &params, &Am1Options::default()).unwrap();
        let uhf = run_am1(
            &mol,
            &params,
            &Am1Options {
                reference: ScfReference::Unrestricted,
                ..Am1Options::default()
            },
        )
        .unwrap();
        assert!(!rhf.unrestricted);
        assert!(uhf.unrestricted, "forced reference did not select UHF");
        assert!(
            (rhf.total_ev - uhf.total_ev).abs() < 1e-6,
            "UHF singlet != RHF energy"
        );
        // Net spin of a (symmetric) singlet must be ≈ 0.
        let spin = uhf.spin_density.as_ref().unwrap();
        let n_spin: f64 = (0..spin.rows).map(|i| spin[(i, i)]).sum();
        assert!(n_spin.abs() < 1e-6, "unexpected net spin {n_spin}");
    }

    #[test]
    fn forced_rhf_singlet_matches_auto() {
        // Explicitly restricting a closed shell is identical to Auto.
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let auto = run_am1(&mol, &params, &Am1Options::default()).unwrap();
        let rhf = run_am1(
            &mol,
            &params,
            &Am1Options {
                reference: ScfReference::Restricted,
                ..Am1Options::default()
            },
        )
        .unwrap();
        assert!(!rhf.unrestricted);
        assert!((auto.total_ev - rhf.total_ev).abs() < 1e-12);
    }

    #[test]
    fn restricted_rejects_open_shell() {
        // RHF cannot represent an open shell (no ROHF): a doublet request must be an error.
        let xyz = "4\nmethyl\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.9344 0.0\nH -0.5395 -0.9344 0.0\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let res = run_am1(
            &mol,
            &params,
            &Am1Options {
                multiplicity: 2,
                reference: ScfReference::Restricted,
                ..Am1Options::default()
            },
        );
        assert!(
            res.is_err(),
            "restricted open-shell request should be rejected"
        );
    }
}
