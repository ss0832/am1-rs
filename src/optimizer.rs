// SPDX-License-Identifier: GPL-3.0-or-later

//! L-BFGS geometry optimization on the AM1 energy surface, driven by the closed-form gradient of
//! [`crate::gradient`]. Positions are Bohr internally; gradients are eV/Bohr.
//!
//! The descent itself, `minimize`, is shared by the molecular, the divide-and-conquer and the
//! periodic relaxations, which differ in their variables and in what they carry along.
//!
//! A relaxation follows the gradient, so a start that a symmetry keeps from bending (a linear
//! water, a planar ammonia) stays on that symmetry and converges to a saddle point. A vibrational
//! analysis of the result tells.

use crate::error::{Am1Error, Result};
use crate::gradient::closed_form_gradient_from;
use crate::math::Vec3;
use crate::params::Am1Parameters;
use crate::scf::{Am1Options, Am1Result};
use crate::system::Molecule;

#[derive(Clone, Debug)]
pub struct OptOptions {
    pub max_iter: usize,
    /// Convergence on the max gradient component (eV/Bohr).
    pub gtol: f64,
    /// L-BFGS history length.
    pub history: usize,
}

impl Default for OptOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            gtol: 1.0e-3,
            history: 8,
        }
    }
}

/// Limited-memory BFGS memory and its two-loop recursion.
///
/// Split out of [`optimize`] so that [`crate::pbc::optimizer`] can relax a periodic cell with the
/// same quasi-Newton step rather than a second copy of it. The recursion is the textbook one; what
/// is worth stating is the two guards, both of which are in it because they were needed:
///
/// * the initial scaling on an **empty** history is `0.1 / max|g|`, a deliberately short first
///   step — a plain `H₀ = I` moves an atom by the full gradient in eV/Bohr, which for a bad
///   starting geometry is several Bohr;
/// * a curvature pair is only stored when `sᵀy` is positive on the scale of `|s||y|`, because a
///   non-positive one would make the implicit Hessian indefinite and the next direction uphill.
///   (An absolute threshold, as through 0.2.3, also discards every pair of a soft variable near
///   its minimum, and a cell relaxation then creeps on a stale scaling for ever.)
#[derive(Clone, Debug)]
pub struct Lbfgs {
    s: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    rho: Vec<f64>,
    history: usize,
}

impl Lbfgs {
    pub fn new(history: usize) -> Self {
        Self {
            s: Vec::new(),
            y: Vec::new(),
            rho: Vec::new(),
            history: history.max(1),
        }
    }

    /// The quasi-Newton search direction `−H g`, guaranteed to be downhill.
    pub fn direction(&self, g: &[f64], max_grad: f64) -> Vec<f64> {
        let mut q = g.to_vec();
        let m = self.s.len();
        let mut alpha = vec![0.0; m];
        for i in (0..m).rev() {
            let a = self.rho[i] * dot(&self.s[i], &q);
            alpha[i] = a;
            axpy(&mut q, -a, &self.y[i]);
        }
        let gamma = if m > 0 {
            let sy = dot(&self.s[m - 1], &self.y[m - 1]);
            let yy = dot(&self.y[m - 1], &self.y[m - 1]);
            if yy > 0.0 {
                sy / yy
            } else {
                1.0
            }
        } else {
            // Cautious first step.
            0.1 / max_grad.max(1.0e-6)
        };
        for v in q.iter_mut() {
            *v *= gamma;
        }
        for i in 0..m {
            let beta = self.rho[i] * dot(&self.y[i], &q);
            axpy(&mut q, alpha[i] - beta, &self.s[i]);
        }
        let mut d: Vec<f64> = q.iter().map(|v| -v).collect();
        // Guard against uphill directions.
        let slope = dot(&d, g);
        if !slope.is_finite() || slope >= 0.0 {
            d = g.iter().map(|v| -v * 0.1 / max_grad.max(1.0e-6)).collect();
        }
        d
    }

    /// Record a curvature pair, dropping it when it would make the implicit Hessian indefinite.
    pub fn push(&mut self, s: Vec<f64>, y: Vec<f64>) {
        let sy = dot(&s, &y);
        let floor = 1.0e-10 * (dot(&s, &s) * dot(&y, &y)).sqrt();
        if sy.is_nan() || floor.is_nan() || sy <= floor {
            return;
        }
        self.s.push(s);
        self.y.push(y);
        self.rho.push(1.0 / sy);
        if self.s.len() > self.history {
            self.s.remove(0);
            self.y.remove(0);
            self.rho.remove(0);
        }
    }
}

/// Why a relaxation stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Termination {
    /// Every criterion is met.
    Converged,
    /// [`OptOptions::max_iter`] steps were taken.
    IterationLimit,
    /// No point along the search direction lowers the energy, even from a fresh start: the
    /// surface is flat or uneven at the resolution the SCF tolerances leave.
    LineSearch,
    /// No energy could be had anywhere along the search direction; the last error met.
    Calculation(String),
}

impl std::fmt::Display for Termination {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Converged => write!(f, "converged"),
            Self::IterationLimit => write!(f, "reached the iteration limit"),
            Self::LineSearch => write!(f, "found no lower energy along the search direction"),
            Self::Calculation(e) => write!(f, "could not calculate the next geometry: {e}"),
        }
    }
}

/// A point on the surface, with whatever the caller wants to keep of the calculation there.
pub(crate) struct Point<S> {
    pub x: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
    /// Whether the caller's own criteria are met here.
    pub converged: bool,
    /// Whether the surface ends here: the caller has to set it up anew before going on.
    pub edge: bool,
    pub state: S,
}

/// How [`minimize`] steps.
pub(crate) struct Descent<'a> {
    pub max_iter: usize,
    pub history: usize,
    /// Rise in energy (eV) that is not distinguishable from none. Within it a trial is accepted
    /// if it brings the gradient down.
    pub noise: f64,
    /// The factor, at most one, by which a step has to be shortened to be of a sensible length.
    pub limit: &'a dyn Fn(&[f64]) -> f64,
}

/// Walk downhill from `start` until its criteria are met or there is nothing more to do.
///
/// Returns the last point, the number of steps taken and the reason for stopping, or an error if the
/// calculation was interrupted. `accepted` sees
/// every step. Where the last point is an [`edge`](Point::edge) that is the reason, whatever is
/// returned beside it.
pub(crate) fn minimize<S>(
    start: Point<S>,
    how: &Descent<'_>,
    mut evaluate: impl FnMut(Vec<f64>) -> Result<Point<S>>,
    mut accepted: impl FnMut(&Point<S>),
) -> Result<(Point<S>, usize, Termination)> {
    let mut at = start;
    let mut memory = Lbfgs::new(how.history);
    for steps in 0.. {
        if at.converged {
            return Ok((at, steps, Termination::Converged));
        }
        if steps >= how.max_iter {
            return Ok((at, steps, Termination::IterationLimit));
        }
        let largest = max_abs(at.gradient.iter().copied());
        let next = loop {
            let mut d = memory.direction(&at.gradient, largest);
            let shrink = (how.limit)(&d).min(1.0);
            d.iter_mut().for_each(|v| *v *= shrink);
            let slope = dot(&at.gradient, &d);

            // Backtracking with the Armijo condition.
            let mut step = 1.0;
            let mut failure;
            let found = loop {
                let mut x = at.x.clone();
                axpy(&mut x, step, &d);
                match evaluate(x) {
                    Ok(p) => {
                        failure = None;
                        let down = p.energy <= at.energy + 1.0e-4 * step * slope;
                        let level = p.energy <= at.energy + how.noise
                            && max_abs(p.gradient.iter().copied()) < largest;
                        if down || level {
                            break Ok(p);
                        }
                    }
                    Err(Am1Error::Interrupted) => return Err(Am1Error::Interrupted),
                    Err(e) => failure = Some(e),
                }
                step *= 0.5;
                if step < 1.0e-7 {
                    break Err(failure);
                }
            };
            let failure = match found {
                Ok(p) => break p,
                Err(failure) => failure,
            };
            if memory.s.is_empty() {
                let why = match failure {
                    Some(e) => Termination::Calculation(e.to_string()),
                    None => Termination::LineSearch,
                };
                return Ok((at, steps, why));
            }
            // The curvature gathered so far may be what misled it: once more, from none.
            memory = Lbfgs::new(how.history);
        };
        memory.push(
            next.x.iter().zip(&at.x).map(|(a, b)| a - b).collect(),
            next.gradient
                .iter()
                .zip(&at.gradient)
                .map(|(a, b)| a - b)
                .collect(),
        );
        at = next;
        accepted(&at);
        if at.edge {
            return Ok((at, steps + 1, Termination::IterationLimit));
        }
    }
    unreachable!("the loop above has no end but its returns")
}

/// A force that has to come below nothing never does.
pub(crate) fn check_force_tolerance(gtol: f64) -> Result<()> {
    if gtol > 0.0 && gtol.is_finite() {
        return Ok(());
    }
    Err(Am1Error::InvalidInput(format!(
        "gtol must be a positive, finite number, got {gtol}"
    )))
}

/// The largest magnitude, or NaN if there is one: `f64::max` would drop it, and a NaN force would
/// read as a converged one.
pub(crate) fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |m: f64, v| {
        if m.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            m.max(v.abs())
        }
    })
}

/// The longest move of an atom allowed in one step, Bohr.
pub(crate) const MAX_ATOM_STEP: f64 = 0.5;

/// The factor that keeps every atom's move within [`MAX_ATOM_STEP`].
pub(crate) fn limit_atom_steps(d: &[f64]) -> f64 {
    let longest = d
        .chunks_exact(3)
        .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
        .fold(0.0, f64::max);
    if longest > MAX_ATOM_STEP {
        MAX_ATOM_STEP / longest
    } else {
        1.0
    }
}

/// Refuse a surface with no minimum: a charged molecule in a uniform field runs away along it.
pub(crate) fn check_bounded(molecule: &Molecule, options: &Am1Options) -> Result<()> {
    let in_field = options.electric_field.is_some_and(|f| f.norm() > 0.0);
    let charge = options.charge;
    if in_field && charge.abs() > 1.0e-9 && !molecule.atoms.is_empty() {
        return Err(Am1Error::InvalidInput(format!(
            "a molecule of charge {charge} in a uniform electric field has no equilibrium \
             geometry: the field accelerates it as a whole. Relax it without the field"
        )));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct OptStep {
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub max_gradient: f64,
    pub positions: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub struct OptResult {
    pub molecule: Molecule,
    pub scf: Am1Result,
    pub converged: bool,
    /// Steps taken: one less than there are points in [`Self::trajectory`].
    pub iterations: usize,
    pub termination: Termination,
    pub trajectory: Vec<OptStep>,
}

/// Relax the atoms.
///
/// The lowest SCF state is searched for at the first geometry and at the last, and followed in
/// between: the search takes ten times as long as the rest of a step. If another state has come to
/// lie below by the end, the relaxation goes on in that one.
pub fn optimize(
    molecule: &Molecule,
    params: &Am1Parameters,
    scf_options: &Am1Options,
    opt: &OptOptions,
) -> Result<OptResult> {
    check_force_tolerance(opt.gtol)?;
    // Under a cell the cutoffs are settled once, for the structure the run starts from.
    let options = scf_options.prepared(molecule)?.1;
    check_bounded(molecule, &options)?;
    let evaluate = |x: Vec<f64>, near: Option<&Am1Result>| {
        let mut m = molecule.clone();
        set_positions(&mut m, &x);
        let g = closed_form_gradient_from(near, &m, params, &options)?;
        Ok(Point {
            x,
            energy: g.energy_ev,
            converged: g.max_gradient < opt.gtol,
            gradient: flatten_grad(&g.gradient),
            edge: false,
            state: (m, g.scf),
        }) as Result<Point<(Molecule, Am1Result)>>
    };
    let step_of = |p: &Point<(Molecule, Am1Result)>| OptStep {
        energy_ev: p.energy,
        heat_of_formation_kcal: p.state.1.heat_of_formation_kcal,
        max_gradient: max_abs(p.gradient.iter().copied()),
        positions: unflatten(&p.x),
    };
    let mut start = evaluate(flatten(molecule), None)?;
    let mut trajectory = vec![step_of(&start)];
    let mut iterations = 0;
    let (end, termination) = loop {
        let how = Descent {
            max_iter: opt.max_iter - iterations,
            history: opt.history,
            noise: 1.0e-7,
            limit: &limit_atom_steps,
        };
        // The state of the last point accepted: one that a rejected step came to is not followed back.
        let near = std::cell::RefCell::new(start.state.1.clone());
        let next = |x: Vec<f64>| evaluate(x, Some(&near.borrow()));
        let (end, steps, termination) = minimize(start, &how, next, |p| {
            near.replace(p.state.1.clone());
            trajectory.push(step_of(p));
        })?;
        if steps == 0 {
            break (end, termination);
        }
        iterations += steps;
        match evaluate(end.x.clone(), None) {
            Ok(lower) if lower.energy < end.energy - crate::scf_engine::SAME_STATE => {
                if let Some(last) = trajectory.last_mut() {
                    *last = step_of(&lower);
                }
                start = lower;
            }
            Err(Am1Error::Interrupted) => return Err(Am1Error::Interrupted),
            _ => break (end, termination),
        }
    };
    Ok(OptResult {
        molecule: end.state.0,
        scf: end.state.1,
        converged: termination == Termination::Converged,
        iterations,
        termination,
        trajectory,
    })
}

pub(crate) fn flatten(mol: &Molecule) -> Vec<f64> {
    let mut v = Vec::with_capacity(3 * mol.atoms.len());
    for a in &mol.atoms {
        v.push(a.position.x);
        v.push(a.position.y);
        v.push(a.position.z);
    }
    v
}
pub(crate) fn flatten_grad(g: &[Vec3]) -> Vec<f64> {
    let mut v = Vec::with_capacity(3 * g.len());
    for gi in g {
        v.push(gi.x);
        v.push(gi.y);
        v.push(gi.z);
    }
    v
}
pub(crate) fn unflatten(x: &[f64]) -> Vec<Vec3> {
    x.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect()
}
pub(crate) fn set_positions(mol: &mut Molecule, x: &[f64]) {
    for (i, a) in mol.atoms.iter_mut().enumerate() {
        a.position = Vec3::new(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
    }
}
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(crate) fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizes_water() {
        // Start from a distorted water; expect relaxation toward the AM1 minimum
        // (dHf about -59.24 kcal/mol, r(OH) about 0.96 A, angle about 103.5 deg).
        let xyz = "3\nwater\nO 0.0 0.0 0.0\nH 1.05 0.0 0.0\nH -0.30 1.02 0.0\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Am1Parameters::standard().unwrap();
        let res = optimize(
            &mol,
            &params,
            &Am1Options::default(),
            &OptOptions::default(),
        )
        .unwrap();
        eprintln!(
            "opt H2O: converged={} iters={} dHf={:.3} kcal/mol maxgrad={:.2e}",
            res.converged,
            res.iterations,
            res.scf.heat_of_formation_kcal,
            res.trajectory.last().unwrap().max_gradient
        );
        assert!(res.converged);
        assert!((res.scf.heat_of_formation_kcal - (-59.24)).abs() < 0.3);
        assert!(res.trajectory.last().unwrap().energy_ev < res.trajectory[0].energy_ev);
    }
}
