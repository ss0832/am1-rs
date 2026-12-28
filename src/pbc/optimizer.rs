// SPDX-License-Identifier: GPL-3.0-or-later

//! **Geometry optimization under periodic boundary conditions.**
//!
//! [`crate::optimizer::optimize`] relaxes a molecule against the molecular gradient. It cannot
//! relax a periodic structure: the gradient it drives on is the molecular one, and it has no way
//! to move the lattice at all. This module drives on [`crate::pbc::pbc_gradient`] — forces *and*
//! stress from the k-point SCF — so both the atoms and the cell can relax.
//!
//! # Two sets of variables, and why they are not both Cartesian
//!
//! With the cell fixed, the variables are the Cartesian positions and this is the molecular
//! optimizer with a periodic gradient underneath.
//!
//! With the cell free they cannot be. An atom at a Cartesian position does not stay at the same
//! place in the *structure* when the lattice deforms — relaxing the cell would drag every atom out
//! of its site and the two motions would fight each other. The standard variables are therefore
//!
//! * the **sites** `s`, where the atoms would be in the cell the run started with; and
//! * a **strain** `ε` measured from that cell, which carries lattice and atoms together,
//!   `h = (I + ε) h_ref` and `r = (I + ε) s`, so an atom on a symmetry site stays on it.
//!
//! Their gradients are `∂E/∂s = (I + ε)ᵀ ∂E/∂r` and `∂E/∂ε = Ω σ (I + ε)⁻ᵀ`, with `σ` the stress of
//! [`crate::pbc::gradient`]. At a target pressure `P` the objective is the enthalpy `E + PΩ`, and
//! `σ` becomes `σ + P I`. With smeared occupations `E` is the free energy, which is what the
//! forces are derivatives of.
//!
//! # What is frozen
//!
//! The strain lies in the space the periodic vectors span, however that is oriented: one
//! component for a chain, three for a slab, six for a crystal. A slab's vacuum has no cell to
//! relax.
//!
//! The **cutoffs** are settled for a cell and held while it moves a little. The exchange cutoff
//! follows the repeat of the k-mesh (see [`PbcOptions::limit_exchange_to_mesh`]), and a cutoff that
//! moved with the strain would be a force that no stress accounts for. When the cell has shrunk by
//! two per cent from where they were settled, or grown by ten, they are settled again; and when the
//! relaxation converges, or stops, once more, until the two agree. What is returned therefore has
//! the energy, forces and stress of a separate calculation on it. Between one settling and the next
//! the energy of the same structure changes a little, and the trajectory holds the later value.
//!
//! A cell that shrinks until its mesh is too coarse for it ends the run with
//! [`Termination::Calculation`], at the last structure that has an energy.
//!
//! # Convergence
//!
//! On the physical quantities, not on the step: the largest Cartesian force component against
//! [`PbcOptOptions::gtol`], and, when the cell is free, the largest component of `σ + P I`
//! against [`PbcOptOptions::stress_tol`]. A run that stops for any other reason says which in
//! [`PbcOptResult::termination`]. An SCF that did not converge is no energy at all: such a trial
//! is a failed step, and such a start is an error.

use crate::error::{Am1Error, Result};
use crate::lattice::Lattice;
use crate::math::Vec3;
use crate::optimizer::{
    limit_atom_steps, max_abs, minimize, Descent, Point, Termination, MAX_ATOM_STEP,
};
use crate::params::Am1Parameters;
use crate::pbc::gradient::{pbc_gradient, PbcGradient};
use crate::pbc::scf::{run_pbc_scf, PbcOptions, PbcResult};
use crate::pbc::setup::{exchange_limit, longest_copy};
use crate::system::Molecule;

/// Settings for [`optimize_periodic`].
#[derive(Clone, Debug)]
pub struct PbcOptOptions {
    pub max_iter: usize,
    /// Convergence on the largest Cartesian force component (eV/Bohr).
    pub gtol: f64,
    /// L-BFGS history length.
    pub history: usize,
    /// Relax the lattice against the stress as well as the atoms against the forces.
    pub relax_cell: bool,
    /// Target pressure, eV per Bohr^d with `d` the number of periodic directions.
    ///
    /// Positive compresses. Setting it without [`Self::relax_cell`] is an error: at a fixed cell
    /// it would change nothing.
    pub pressure: f64,
    /// Convergence on the largest free component of `σ + P I` (same units as the stress).
    pub stress_tol: f64,
    /// The length (Bohr) a strain of one counts as beside a displacement of the atoms. `None`
    /// uses `2√N`, which makes the two about equally stiff.
    pub cell_factor: Option<f64>,
}

impl Default for PbcOptOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            gtol: 1.0e-3,
            history: 8,
            relax_cell: false,
            pressure: 0.0,
            stress_tol: 1.0e-5,
            cell_factor: None,
        }
    }
}

/// One accepted step of a periodic relaxation.
#[derive(Clone, Debug)]
pub struct PbcOptStep {
    /// Free energy (the energy, without smearing), eV.
    pub energy_ev: f64,
    /// Largest Cartesian force component, eV/Bohr.
    pub max_force: f64,
    /// Largest component of `σ + P I`; zero when the cell is fixed.
    pub max_stress: f64,
    pub positions: Vec<Vec3>,
    pub cell: Lattice,
}

/// The outcome of a periodic relaxation.
#[derive(Clone, Debug)]
pub struct PbcOptResult {
    /// The relaxed structure: positions **and** cell.
    pub molecule: Molecule,
    pub scf: PbcResult,
    pub gradient: PbcGradient,
    pub converged: bool,
    /// Steps taken: one less than there are points in [`Self::trajectory`].
    pub iterations: usize,
    pub termination: Termination,
    pub trajectory: Vec<PbcOptStep>,
}

/// Largest strain component one step may add.
const MAX_STRAIN_STEP: f64 = 0.03;

/// How far the exchange cutoff in use may exceed the one its cell supports before the cutoffs are
/// settled anew, and before a step is refused. The exchange is tapered, so that a cutoff a little
/// too long counts next to nothing twice; one much too long finds many electron volts of binding
/// that do not exist.
const OVERREACH: [f64; 2] = [1.02, 1.05];

/// The same the other way: a cell that has grown supports a longer cutoff.
const UNDERREACH: f64 = 0.9;

/// Times the cutoffs are settled anew. A cell that shrinks to a third takes sixty.
const MAX_ROUNDS: usize = 200;

/// Relax a periodic structure with L-BFGS on the analytic forces and stress.
pub fn optimize_periodic(
    molecule: &Molecule,
    params: &Am1Parameters,
    scf_options: &PbcOptions,
    opt: &PbcOptOptions,
) -> Result<PbcOptResult> {
    let mut reference = molecule
        .cell
        .ok_or_else(|| Am1Error::InvalidInput("a periodic optimization needs a cell".into()))?;
    let nat = molecule.atoms.len();
    if nat == 0 {
        return Err(Am1Error::InvalidInput(
            "a periodic optimization needs at least one atom".into(),
        ));
    }
    if opt.relax_cell && reference.n_periodic() == 0 {
        return Err(Am1Error::InvalidInput(
            "relax_cell was requested for a cell with no periodic directions".into(),
        ));
    }
    if !opt.pressure.is_finite() || (opt.pressure != 0.0 && !opt.relax_cell) {
        return Err(Am1Error::InvalidInput(format!(
            "a target pressure ({}) needs a finite value and `relax_cell`",
            opt.pressure
        )));
    }
    crate::optimizer::check_force_tolerance(opt.gtol)?;
    if opt.relax_cell && !(opt.stress_tol > 0.0 && opt.stress_tol.is_finite()) {
        return Err(Am1Error::InvalidInput(format!(
            "stress_tol must be a positive, finite number, got {}",
            opt.stress_tol
        )));
    }
    let length = opt.cell_factor.unwrap_or(2.0 * (nat as f64).sqrt());
    if !(length > 0.0 && length.is_finite()) {
        return Err(Am1Error::InvalidInput(format!(
            "cell_factor must be a positive length, got {length}"
        )));
    }

    let mut options = scf_options.prepared(molecule)?.1;
    if opt.relax_cell && reference.n_periodic() < 3 && options.charge.abs() > 1.0e-9 {
        return Err(Am1Error::InvalidInput(format!(
            "a charged {} has no equilibrium cell: its energy per length or area depends on where \
             the charge that neutralizes it is placed. Relax the atoms at a fixed cell, or give the \
             cell counter-ions",
            if reference.n_periodic() == 1 { "chain" } else { "slab" }
        )));
    }
    let mut current = molecule.clone();
    let mut trajectory: Vec<PbcOptStep> = Vec::new();
    let mut iterations = 0;
    let mut rounds = 0;
    let (state, termination) = loop {
        rounds += 1;
        let problem = Relaxation {
            template: &current,
            reference,
            params,
            options: &options,
            limited: (
                scf_options,
                opt.relax_cell && scf_options.limit_exchange_to_mesh,
            ),
            opt,
            length,
            strains: if opt.relax_cell {
                strain_basis(&reference)
            } else {
                Vec::new()
            },
        };
        let start = problem.evaluate(problem.start())?;
        // With new cutoffs the same structure has another energy, and this is the one to report.
        trajectory.pop();
        trajectory.push(start.state.step.clone());
        let settled_here = (start.state.clone(), trajectory.len());
        let limit = |d: &[f64]| problem.limit(d);
        let how = Descent {
            max_iter: opt.max_iter.saturating_sub(iterations),
            history: opt.history,
            // A pair entering or leaving the image list moves the energy by this much, and with
            // the cell free that happens all the time.
            noise: nat as f64 * if opt.relax_cell { 1.0e-5 } else { 1.0e-7 },
            limit: &limit,
        };
        let (point, steps, termination) = minimize(
            start,
            &how,
            |x| problem.evaluate(x),
            |p| trajectory.push(p.state.step.clone()),
        )?;
        iterations += steps;
        if !opt.relax_cell {
            break (point.state, termination);
        }
        // Whatever ended the round, what is returned has the energy a separate calculation on it
        // gives.
        match scf_options.prepared(&point.state.molecule) {
            Ok((_, settled)) => {
                let same = (settled.realspace_cutoff, settled.exchange_cutoff)
                    == (options.realspace_cutoff, options.exchange_cutoff);
                if same && !point.edge {
                    break (point.state, termination);
                }
                if rounds >= MAX_ROUNDS {
                    break (point.state, Termination::IterationLimit);
                }
                options = settled;
                reference = point.state.molecule.cell.unwrap_or(reference);
                current = point.state.molecule;
            }
            // The cell has shrunk to where the mesh is too coarse for it. Go back to the last
            // structure that has an energy.
            Err(e) => {
                let (state, points) = settled_here;
                iterations -= trajectory.len() - points;
                trajectory.truncate(points);
                break (state, Termination::Calculation(e.to_string()));
            }
        }
    };
    Ok(PbcOptResult {
        molecule: state.molecule,
        scf: state.scf,
        gradient: state.gradient,
        converged: termination == Termination::Converged,
        iterations,
        termination,
        trajectory,
    })
}

#[derive(Clone)]
struct State {
    molecule: Molecule,
    scf: PbcResult,
    gradient: PbcGradient,
    step: PbcOptStep,
}

/// One round: everything that is fixed while the variables move.
struct Relaxation<'a> {
    template: &'a Molecule,
    /// The cell the strain is measured from.
    reference: Lattice,
    params: &'a Am1Parameters,
    options: &'a PbcOptions,
    /// The options as given, and whether the exchange cutoff has to follow the cell.
    limited: (&'a PbcOptions, bool),
    opt: &'a PbcOptOptions,
    /// [`PbcOptOptions::cell_factor`].
    length: f64,
    strains: Vec<[[f64; 3]; 3]>,
}

impl Relaxation<'_> {
    /// The variables of the structure as given: its positions, and no strain.
    fn start(&self) -> Vec<f64> {
        let mut x = crate::optimizer::flatten(self.template);
        x.resize(x.len() + self.strains.len(), 0.0);
        x
    }

    /// `I + ε`.
    fn deformation(&self, x: &[f64]) -> [[f64; 3]; 3] {
        let mut f = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let packed = &x[3 * self.template.atoms.len()..];
        for (v, basis) in packed.iter().zip(&self.strains) {
            for i in 0..3 {
                for j in 0..3 {
                    f[i][j] += v / self.length * basis[i][j];
                }
            }
        }
        f
    }

    /// Shorten a step until no atom and no strain moves too far.
    fn limit(&self, d: &[f64]) -> f64 {
        let (atoms, strain) = d.split_at(3 * self.template.atoms.len());
        let largest = max_abs(strain.iter().copied()) / self.length;
        let extent = self
            .template
            .atoms
            .iter()
            .fold(0.0_f64, |m, a| m.max(a.position.norm()));
        // Both ways of saying that the cell changes shape too much at once.
        let cap = MAX_STRAIN_STEP.min(4.0 * MAX_ATOM_STEP / extent.max(1.0));
        let factor = limit_atom_steps(atoms);
        if largest > cap {
            factor.min(cap / largest)
        } else {
            factor
        }
    }

    /// The exchange cutoff in use as a multiple of the one it would be for `cell`.
    fn exchange_reach(&self, cell: &Lattice) -> f64 {
        let (given, true) = self.limited else {
            return 1.0;
        };
        let reach = longest_copy(given.exchange_cutoff, self.options.realspace_cutoff);
        let longest = exchange_limit(cell, given.sampling(), reach);
        let now = match (given.exchange_cutoff, longest) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        match (self.options.exchange_cutoff, now) {
            (Some(used), Some(now)) => used / now,
            _ => 1.0,
        }
    }

    fn evaluate(&self, x: Vec<f64>) -> Result<Point<State>> {
        let nat = self.template.atoms.len();
        let f = self.deformation(&x);
        let apply = |v: Vec3| {
            Vec3::new(
                f[0][0] * v.x + f[0][1] * v.y + f[0][2] * v.z,
                f[1][0] * v.x + f[1][1] * v.y + f[1][2] * v.z,
                f[2][0] * v.x + f[2][1] * v.y + f[2][2] * v.z,
            )
        };
        let columns = [0, 1, 2].map(|j| Vec3::new(f[0][j], f[1][j], f[2][j]));
        let volume = columns[0].dot(columns[1].cross(columns[2]));
        if !(0.1..10.0).contains(&volume) {
            return Err(Am1Error::InvalidInput(format!(
                "the cell has changed to {volume:.3} times the size it started from; it is \
                 collapsing or flying apart rather than relaxing"
            )));
        }
        let mut molecule = self.template.clone();
        for (a, atom) in molecule.atoms.iter_mut().enumerate() {
            atom.position = apply(Vec3::new(x[3 * a], x[3 * a + 1], x[3 * a + 2]));
        }
        let h = self.reference.cell.col;
        let cell = if self.strains.is_empty() {
            self.reference
        } else {
            Lattice::from_vectors(
                apply(h[0]),
                apply(h[1]),
                apply(h[2]),
                self.reference.periodic,
            )?
        };
        molecule.cell = Some(cell);
        let reach = self.exchange_reach(&cell);
        if reach > OVERREACH[1] {
            return Err(Am1Error::InvalidInput(
                "the step makes the cell too small for the exchange cutoff in use".into(),
            ));
        }

        let scf = run_pbc_scf(&molecule, self.params, self.options)?;
        if !scf.converged {
            return Err(Am1Error::ScfNotConverged {
                iterations: scf.iterations,
                error: f64::NAN,
            });
        }
        let gradient = pbc_gradient(&molecule, self.params, self.options, &scf)?;

        let mut g = vec![0.0; x.len()];
        for (a, dr) in gradient.gradient.iter().enumerate() {
            for (i, column) in columns.iter().enumerate() {
                g[3 * a + i] = column.dot(*dr);
            }
        }
        // `Ω (σ + P I) (I + ε)⁻ᵀ`, the rows of whose last factor are those of the inverse.
        let inverse = crate::math::Mat3::from_columns(columns[0], columns[1], columns[2])
            .inverse_rows(1.0e-12)
            .ok_or_else(|| Am1Error::InvalidInput("the strained cell is singular".into()))?;
        let mut sigma = [[0.0_f64; 3]; 3];
        for (i, row) in sigma.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = gradient.stress.col[j].get(i) + if i == j { self.opt.pressure } else { 0.0 };
            }
        }
        let mut max_stress = 0.0;
        for (k, basis) in self.strains.iter().enumerate() {
            let mut along = 0.0;
            let mut residual = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    // `[σ F⁻ᵀ]_ij = Σ_m σ_im (F⁻¹)_jm`
                    let v: f64 = (0..3).map(|m| sigma[i][m] * inverse[j].get(m)).sum();
                    along += v * basis[i][j];
                    residual += sigma[i][j] * basis[i][j];
                }
            }
            // A shear appears twice in its basis tensor, a normal strain once.
            let weight: f64 = basis.iter().flatten().map(|b| b * b).sum();
            max_stress = max_abs([max_stress, residual / weight]);
            g[3 * nat + k] = cell.measure() * along / self.length;
        }

        let free = scf.free_energy_ev();
        let step = PbcOptStep {
            energy_ev: free,
            max_force: gradient.max_gradient,
            max_stress,
            positions: molecule.atoms.iter().map(|a| a.position).collect(),
            cell,
        };
        Ok(Point {
            x,
            energy: free + self.opt.pressure * cell.measure(),
            gradient: g,
            converged: step.max_force < self.opt.gtol
                && (self.strains.is_empty() || max_stress < self.opt.stress_tol),
            edge: !(UNDERREACH..=OVERREACH[0]).contains(&reach),
            state: State {
                molecule,
                scf,
                gradient,
                step,
            },
        })
    }
}

/// The symmetric strains of the space the periodic vectors span: `u_i u_jᵀ`, symmetrized, over an
/// orthonormal basis of it.
///
/// Symmetric because the antisymmetric part of a strain is a rigid rotation, which changes no
/// energy and would make the search space degenerate.
fn strain_basis(cell: &Lattice) -> Vec<[[f64; 3]; 3]> {
    let mut axes: Vec<Vec3> = Vec::new();
    for i in cell.periodic_axes() {
        let mut v = cell.cell.col[i];
        for u in &axes {
            v -= *u * u.dot(v);
        }
        axes.push(v / v.norm());
    }
    let mut out = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        for v in &axes[i..] {
            let same = std::ptr::eq(u, v);
            let (u, v) = (u.to_array(), v.to_array());
            out.push(std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    if same {
                        u[a] * u[b]
                    } else {
                        u[a] * v[b] + v[a] * u[b]
                    }
                })
            }));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbc::kpoints::KMesh;
    use crate::system::Atom;

    const ANG: f64 = crate::constants::ANGSTROM_TO_BOHR;

    fn options() -> PbcOptions {
        PbcOptions {
            kmesh: KMesh::MonkhorstPack([1, 1, 4]),
            realspace_cutoff: 60.0,
            exchange_cutoff: Some(20.0),
            e_tol: 1.0e-11,
            p_tol: 1.0e-10,
            max_scf: 500,
            ..PbcOptions::default()
        }
    }

    /// An H₂ chain with the bond stretched away from AM1's own minimum: the relaxation has to
    /// shorten it and lower the energy, driving the force below the tolerance.
    fn stretched_chain() -> Molecule {
        Molecule::new(vec![
            Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.85 * ANG),
            },
        ])
        .with_cell(
            Lattice::from_vectors(
                Vec3::new(60.0, 0.0, 0.0),
                Vec3::new(0.0, 60.0, 0.0),
                Vec3::new(0.0, 0.0, 6.0),
                [false, false, true],
            )
            .unwrap(),
        )
    }

    #[test]
    fn positions_relax_under_a_fixed_cell() {
        let params = Am1Parameters::standard().unwrap();
        let start = stretched_chain();
        let result = optimize_periodic(
            &start,
            &params,
            &options(),
            &PbcOptOptions {
                max_iter: 40,
                ..PbcOptOptions::default()
            },
        )
        .unwrap();
        let first = result.trajectory.first().unwrap();
        let last = result.trajectory.last().unwrap();
        let bond = (result.molecule.atoms[1].position - result.molecule.atoms[0].position).norm()
            * crate::constants::BOHR_TO_ANGSTROM;
        eprintln!(
            "    {} steps, converged={}, E {:.6} -> {:.6} eV, max|F| {:.2e} -> {:.2e}, r(HH) {:.4} A",
            result.iterations, result.converged, first.energy_ev, last.energy_ev, first.max_force,
            last.max_force, bond
        );
        assert!(result.converged, "the relaxation did not converge");
        assert!(last.energy_ev < first.energy_ev, "the energy went up");
        assert!(last.max_force < 1.0e-3);
        // The cell was fixed, so it must come back byte-identical.
        let cell = result.molecule.cell.unwrap();
        assert_eq!(cell.cell.col[2].z, start.cell.unwrap().cell.col[2].z);
        // AM1's H₂ bond is 0.6766 Å; a chain at 6 Å spacing barely perturbs it.
        assert!((bond - 0.6766).abs() < 0.02, "r(HH) relaxed to {bond} A");
    }

    /// With the cell free, the periodic axis must relax too, and the stress along it must come
    /// down to the tolerance. The two non-periodic axes are frozen by construction — checked,
    /// because straining a vacuum direction changes the reported measure and nothing else.
    #[test]
    fn the_periodic_axis_relaxes_and_the_others_do_not() {
        let params = Am1Parameters::standard().unwrap();
        let start = stretched_chain();
        let result = optimize_periodic(
            &start,
            &params,
            &options(),
            &PbcOptOptions {
                relax_cell: true,
                max_iter: 40,
                stress_tol: 1.0e-5,
                ..PbcOptOptions::default()
            },
        )
        .unwrap();
        let before = start.cell.unwrap();
        let after = result.molecule.cell.unwrap();
        eprintln!(
            "    {} steps, converged={}, c {:.4} -> {:.4} Bohr, max|sigma| {:.2e}",
            result.iterations,
            result.converged,
            before.cell.col[2].z,
            after.cell.col[2].z,
            result.trajectory.last().unwrap().max_stress
        );
        assert_eq!(
            after.cell.col[0].x, before.cell.col[0].x,
            "a non-periodic axis was strained"
        );
        assert_eq!(after.cell.col[1].y, before.cell.col[1].y);
        assert!(
            (after.cell.col[2].z - before.cell.col[2].z).abs() > 1.0e-6,
            "the periodic axis did not move at all"
        );
        assert!(result.trajectory.last().unwrap().max_stress < 1.0e-4);
    }

    /// The derivative with respect to every variable, at a cell already strained by several per
    /// cent: that is where `Ω σ` and `Ω σ (I + ε)⁻ᵀ` part company.
    #[test]
    fn the_enthalpy_gradient_is_right_away_from_the_reference_cell() {
        let params = Am1Parameters::standard().unwrap();
        for periodic in [[true, true, true], [true, false, true]] {
            let cell = Lattice::from_vectors(
                Vec3::new(3.4, 0.3, 0.2) * ANG,
                Vec3::new(0.0, 3.8, 0.1) * ANG,
                Vec3::new(0.4, 0.2, 3.6) * ANG,
                periodic,
            )
            .unwrap();
            let atom = |z, x: f64, y: f64, w: f64| Atom {
                z,
                position: Vec3::new(x, y, w) * ANG,
            };
            let m =
                Molecule::new(vec![atom(9, 0.1, 0.2, 0.1), atom(1, 0.8, 0.6, 0.4)]).with_cell(cell);
            let options = PbcOptions {
                kmesh: KMesh::MonkhorstPack([2, if periodic[1] { 2 } else { 1 }, 2]),
                e_tol: 1.0e-11,
                p_tol: 1.0e-10,
                smearing_ev: 0.0,
                ..PbcOptions::default()
            }
            .prepared(&m)
            .unwrap()
            .1;
            let opt = PbcOptOptions {
                relax_cell: true,
                pressure: 0.002,
                ..PbcOptOptions::default()
            };
            let problem = Relaxation {
                template: &m,
                reference: cell,
                params: &params,
                options: &options,
                limited: (&options, false),
                opt: &opt,
                length: 3.0,
                strains: strain_basis(&cell),
            };
            let mut x = problem.start();
            assert_eq!(x.len(), if periodic[1] { 12 } else { 9 });
            for (k, v) in x[6..].iter_mut().enumerate() {
                *v = 0.12 * (k as f64 + 1.0).sin();
            }
            let here = problem.evaluate(x.clone()).unwrap();
            for k in 0..x.len() {
                let h = 1.0e-4;
                let at = |d: f64| {
                    let mut y = x.clone();
                    y[k] += d;
                    problem.evaluate(y).unwrap().energy
                };
                let fd = (at(h) - at(-h)) / (2.0 * h);
                assert!(
                    (here.gradient[k] - fd).abs() < 2.0e-5,
                    "{periodic:?} variable {k}: {} against {fd}",
                    here.gradient[k]
                );
            }
        }
    }

    /// A molecule without a cell is an error, not a silently molecular optimization.
    #[test]
    fn a_cell_is_required() {
        let params = Am1Parameters::standard().unwrap();
        let mol = Molecule::new(vec![Atom {
            z: 1,
            position: Vec3::zero(),
        }]);
        assert!(optimize_periodic(&mol, &params, &options(), &PbcOptOptions::default()).is_err());
    }
}
