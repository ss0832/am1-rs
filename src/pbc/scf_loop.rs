// SPDX-License-Identifier: GPL-3.0-or-later

//! The self-consistency cycle of the periodic SCF.
//!
//! Every pass diagonalizes a Fock matrix at each k point, fills the bands, and builds the Fock
//! matrix of the density that comes out. Three ways of choosing the next one:
//!
//! * **Energy interpolation** (EDIIS; Kudin, Scuseria & Cancès 2002) far from the solution. The
//!   energy is quadratic in the density, so its value for any mixture of the densities seen so far
//!   is known exactly, and the best mixture is taken.
//! * **Commutator extrapolation** (Pulay's DIIS) once `[F, P]` is small.
//! * **Direct minimization** when neither makes progress and every band is full or empty: L-BFGS
//!   on the rotations of occupied into empty bands, in which no step may raise the energy.
//! * **Optimal damping** (Cancès & Le Bris 2000) in its place when some bands are partly filled:
//!   the energy along the line from the running density to the new one is an exact parabola, and
//!   its minimum is taken. It is slow and it does not oscillate.
//!
//! A converged state can still be a saddle point, with a lower one next to it that keeping to
//! some symmetry hides. Where that is possible at all (open shells, small gaps) the lowest
//! curvature is computed, and the cycle goes on downhill from there.
//!
//! All of it works on densities that belong to orbitals, so the energy reported is an upper bound
//! at every pass and the converged one is second order in what is left of the residual. Through
//! 0.2.3 the density itself was mixed, the energy belonged to no wavefunction, and a trial in
//! difficulty was helped along with a preconditioner that could leave a direction out of the
//! update altogether: some insulating slabs sat at a residual of 3e-4 for ever.

use rayon::prelude::*;

use crate::error::{Am1Error, Result};
use crate::fermi::{fill, Filling, Level};
use crate::linalg::Matrix;
use crate::pbc::complex::{hermitian_eigen, CEigen, CMatrix};
use crate::pbc::kpoints::KPoint;
use crate::pbc::scf::{build_realspace_fock, pulay_from_gram, RealSpaceBlocks, ScfFallback};
use crate::scf_engine::{level, search_gap, Move, CONFIRMED, FAR, NEAR, SAME_STATE};

/// Largest commutator element (eV) at which extrapolation takes over from interpolation.
const PULAY_SWITCH: f64 = 0.5;

/// Passes without halving the commutator before something else is tried.
const PATIENCE: usize = 20;

/// Passes of the first damped stretch; each later one is twice as long.
const DAMPED_PASSES: usize = 15;

/// Saddle points left behind before giving up.
const MAX_DESCENTS: usize = 6;

/// What a cycle is run on. One entry per spin channel wherever there is a `Vec`.
pub(crate) struct Cycle<'a> {
    pub core: &'a RealSpaceBlocks,
    pub pairs: &'a crate::pbc::scf::PeriodicPairs,
    pub basis: &'a crate::basis::Basis,
    pub molecule: &'a crate::system::Molecule,
    pub params: &'a crate::params::Am1Parameters,
    pub long_range: Option<&'a crate::pbc::ewald::LongRangeMonopole>,
    pub k_points: &'a [KPoint],
    /// A fixed operator added to `F(k)`; see [`crate::pbc::scf::run_pbc_scf_with_k_terms`].
    pub k_terms: Option<&'a [CMatrix]>,
    pub electrons: Vec<f64>,
    /// Electrons one band holds at one k point: two for a spin pair, one otherwise.
    pub capacity: f64,
    pub filling: Filling,
}

/// How far to go, and by what means.
#[derive(Clone, Copy)]
pub(crate) struct Controls {
    pub max_iter: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    /// Passes DIIS remembers. Below two, plain linear mixing.
    pub history: usize,
    /// The fraction of the new Fock matrix linear mixing takes.
    pub mixing: f64,
    pub adaptive: bool,
    /// Look for a lower state from every converged one.
    pub check_stability: bool,
    /// Begin with passes that cannot raise the energy, so as to stay with the state of the start.
    pub gentle: bool,
}

/// Bands filled from some Fock matrix.
struct Filled {
    density: Vec<RealSpaceBlocks>,
    pk: Vec<Vec<CMatrix>>,
    entropy: f64,
    band_energy: f64,
    fermi_energy: f64,
    /// Occupied fraction of each band, k point after k point, per channel.
    fractions: Vec<Vec<f64>>,
    /// The smallest distance (eV) at one k point between a band with room and one with electrons.
    gap: f64,
}

/// A density with everything that follows from it.
#[derive(Clone)]
pub(crate) struct State {
    pub density: Vec<RealSpaceBlocks>,
    /// `P(k)`, electrons per band pair, without the k weight.
    pk: Vec<Vec<CMatrix>>,
    /// `F[P](k)`, with [`Cycle::k_terms`].
    fk: Vec<Vec<CMatrix>>,
    pub electronic: f64,
    pub entropy: f64,
    pub band_energy: f64,
    pub fermi_energy: f64,
    fractions: Vec<Vec<f64>>,
    gap: f64,
    /// What the cycle minimizes: the free energy, and the energy in [`Cycle::k_terms`].
    objective: f64,
}

/// Passes over which an energy that does not change counts as converged.
const SETTLED_PASSES: usize = 12;

/// Fock matrices one direct minimization may build.
const MINIMIZER_PASSES: usize = 150;

/// Whether every band is full or empty. A density made from orbitals directly has no fractions.
fn whole(fractions: &[Vec<f64>]) -> bool {
    fractions.iter().flatten().all(|f| f.min(1.0 - f) < 1.0e-6)
}

/// A complex matrix as its real and imaginary parts.
type Pair = (Matrix, Matrix);

/// `A B`.
fn product(a: &Pair, b: &Pair) -> Pair {
    let mut re = a.0.matmul_seq(&b.0);
    a.1.matmul_acc_seq(&b.1, &mut re, -1.0);
    let mut im = a.0.matmul_seq(&b.1);
    a.1.matmul_acc_seq(&b.0, &mut im, 1.0);
    (re, im)
}

/// `A† B`.
fn adjoint_product(a: &Pair, b: &Pair) -> Pair {
    let mut re = a.0.transpose_matmul_seq(&b.0);
    a.1.transpose_matmul_acc_seq(&b.1, &mut re, 1.0);
    let mut im = a.0.transpose_matmul_seq(&b.1);
    a.1.transpose_matmul_acc_seq(&b.0, &mut im, -1.0);
    (re, im)
}

fn columns(m: &Pair, from: usize, to: usize) -> Pair {
    let take = |m: &Matrix| {
        let mut out = Matrix::zeros(m.rows, to - from);
        for i in 0..m.rows {
            for j in from..to {
                out[(i, j - from)] = m[(i, j)];
            }
        }
        out
    };
    (take(&m.0), take(&m.1))
}

/// The orbitals of `C` turned among themselves until `F` is diagonal in them, and its diagonal.
fn semicanonical(c: &Pair, f: &Pair) -> Result<(Pair, Vec<f64>)> {
    if c.0.cols == 0 {
        return Ok((c.clone(), Vec::new()));
    }
    let (re, im) = adjoint_product(c, &product(f, c));
    let mut block = CMatrix { n: re.rows, re, im };
    block.hermitianize();
    let e = hermitian_eigen(&block)?;
    Ok((product(c, &(e.vectors_re, e.vectors_im)), e.values))
}

/// `(Y† Y)⁻¹`.
fn inverse_overlap(y: &Pair) -> Result<Pair> {
    if y.0.cols == 0 {
        return Ok((Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }
    let (re, im) = adjoint_product(y, y);
    let mut overlap = CMatrix { n: re.rows, re, im };
    overlap.hermitianize();
    let e = hermitian_eigen(&overlap)?;
    let u = (e.vectors_re, e.vectors_im);
    let mut scaled = u.clone();
    for part in [&mut scaled.0, &mut scaled.1] {
        for i in 0..part.rows {
            for (j, s) in e.values.iter().enumerate() {
                part[(i, j)] /= s;
            }
        }
    }
    // `(U s⁻¹) U†`
    let mut a = scaled.0.matmul_transpose_seq(&u.0);
    scaled.1.matmul_transpose_acc_seq(&u.1, &mut a, 1.0);
    let mut b = scaled.1.matmul_transpose_seq(&u.0);
    scaled.0.matmul_transpose_acc_seq(&u.1, &mut b, -1.0);
    Ok((a, b))
}

/// The answer of [`Cycle::descent_directions`].
enum Verdict {
    Stable,
    /// A curvature, and densities of lower energy than the state examined, lowest first.
    Unstable(f64, Vec<Filled>),
    Unknown,
}

/// A density that no Fock matrix was diagonalized for.
fn bare(density: Vec<RealSpaceBlocks>, pk: Vec<Vec<CMatrix>>) -> Filled {
    Filled {
        density,
        pk,
        entropy: 0.0,
        band_energy: 0.0,
        fermi_energy: f64::NEG_INFINITY,
        fractions: Vec::new(),
        gap: f64::INFINITY,
    }
}

/// `f C (C†C)⁻¹ C†`, by orthonormalizing the columns.
fn projector((mut re, mut im): (Matrix, Matrix), f: f64) -> CMatrix {
    let (n, m) = (re.rows, re.cols);
    for j in 0..m {
        for _ in 0..2 {
            for i in 0..j {
                // `⟨i|j⟩`
                let (mut a, mut b) = (0.0, 0.0);
                for k in 0..n {
                    a += re[(k, i)] * re[(k, j)] + im[(k, i)] * im[(k, j)];
                    b += re[(k, i)] * im[(k, j)] - im[(k, i)] * re[(k, j)];
                }
                for k in 0..n {
                    let (x, y) = (re[(k, i)], im[(k, i)]);
                    re[(k, j)] -= x * a - y * b;
                    im[(k, j)] -= x * b + y * a;
                }
            }
        }
        let norm = (0..n)
            .map(|k| re[(k, j)].powi(2) + im[(k, j)].powi(2))
            .sum::<f64>()
            .sqrt();
        for k in 0..n {
            re[(k, j)] /= norm;
            im[(k, j)] /= norm;
        }
    }
    let mut p = re.matmul_transpose_seq(&re);
    im.matmul_transpose_acc_seq(&im, &mut p, 1.0);
    let mut q = im.matmul_transpose_seq(&re);
    re.matmul_transpose_acc_seq(&im, &mut q, -1.0);
    let mut out = CMatrix { n, re: p, im: q };
    scale(&mut out, f);
    out
}

/// What a cycle came to.
pub(crate) struct Outcome {
    pub state: State,
    pub converged: bool,
    pub iterations: usize,
    pub fallback: ScfFallback,
    /// `Some(true)` for a minimum, `Some(false)` for a saddle point it could not leave, `None` if
    /// that was not looked into.
    pub stable: Option<bool>,
}

/// Scrambled densities that a metal is started over from, and at most where a run is cheap.
const METAL_STARTS: u64 = 2;
const MOST_METAL_STARTS: u64 = 96;

/// Starts from atoms with some p orbitals full and others empty, where a run is cheap.
const FILLED_IN_TURN: usize = 12;

/// Different metallic states whose electrons are then shared out among the bands, the lowest ones, the
/// bands that may share them, and the ways to do so that are tried.
const MOST_METALS: usize = 6;
const MOST_SHARED: usize = 12;
const MOST_WAYS: usize = 24;

/// Cells up to this many times the shortest repeat away have their bonds scrambled.
const NEXT_CELLS: f64 = 1.5;

/// How many of them are run side by side.
const METAL_BATCH: u64 = 12;

/// How strongly they are scrambled, in turn. No one strength comes upon every state: some lie next to
/// the guess, others are only reached from far away.
const NOISE: [f64; 3] = [1.0, 0.3, 4.0];

/// Orbitals times k points up to which one is.
const CHEAP_CELL: usize = 160;

/// Temperatures (eV) that it is cooled from. A large cell takes the first two only.
const HOT_STARTS: [f64; 6] = [0.25, 1.0, 0.1, 0.5, 2.0, 0.05];

impl Cycle<'_> {
    fn exchange_scale(&self) -> f64 {
        crate::pbc::scf::exchange_scale_for(self.capacity)
    }

    /// `Σ_σ Σ_k w_k tr A(k) B(k)` for Hermitian `A` and `B`.
    fn trace(&self, a: &[Vec<CMatrix>], b: &[Vec<CMatrix>]) -> f64 {
        let mut acc = 0.0;
        for (a, b) in a.iter().zip(b) {
            for ((a, b), k) in a.iter().zip(b).zip(self.k_points) {
                acc += k.weight * a.real_trace_product(b);
            }
        }
        acc
    }

    /// The bands of `F(k)`, filled, and the density they carry.
    fn occupy(&self, fk: &[Vec<CMatrix>]) -> Result<Filled> {
        let nao = self.basis.nao;
        let mut out = Filled {
            density: Vec::with_capacity(fk.len()),
            pk: Vec::with_capacity(fk.len()),
            entropy: 0.0,
            band_energy: 0.0,
            fermi_energy: f64::NEG_INFINITY,
            fractions: Vec::with_capacity(fk.len()),
            gap: f64::INFINITY,
        };
        for (channel, &electrons) in fk.iter().zip(&self.electrons) {
            let eigen = {
                let _t = crate::timing::Timer::start("pbc:eigen");
                channel
                    .par_iter()
                    .map(hermitian_eigen)
                    .collect::<Result<Vec<_>>>()?
            };
            // One Fermi level across the whole zone for this channel.
            let levels: Vec<Level> = eigen
                .iter()
                .zip(self.k_points)
                .flat_map(|(e, k)| {
                    e.values.iter().map(|&energy| Level {
                        energy,
                        weight: self.capacity * k.weight,
                    })
                })
                .collect();
            if levels.iter().any(|l| !l.energy.is_finite()) {
                return Err(Am1Error::ScfDiverged { iterations: 0 });
            }
            let occ = fill(&levels, electrons, self.filling)?;
            out.band_energy += occ.band_energy;
            out.entropy += occ.ts;
            // An empty channel has no chemical potential, and must not set the reported one.
            if electrons > 1.0e-12 {
                out.fermi_energy = out.fermi_energy.max(occ.fermi_energy);
            }

            for (e, f) in eigen.iter().zip(occ.fractions.chunks(nao)) {
                let edge = |keep: &dyn Fn(f64) -> bool| {
                    let of = e.values.iter().zip(f).filter(|(_, f)| keep(**f));
                    of.map(|(e, _)| *e).collect::<Vec<f64>>()
                };
                let empty = edge(&|f| f < 1.0 - 1.0e-6)
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                let filled = edge(&|f| f > 1.0e-6)
                    .into_iter()
                    .fold(f64::NEG_INFINITY, f64::max);
                out.gap = out.gap.min(empty - filled);
            }

            // `P(k) = Σ_i f_i c_i c_i†` over the bands that hold anything.
            let pk: Vec<CMatrix> = eigen
                .par_iter()
                .enumerate()
                .map(|(ki, e)| {
                    let fractions = &occ.fractions[ki * nao..(ki + 1) * nao];
                    let filled: Vec<usize> =
                        (0..nao).filter(|&i| fractions[i].abs() > 1.0e-16).collect();
                    let n = filled.len();
                    let (mut cr, mut ci) = (Matrix::zeros(nao, n), Matrix::zeros(nao, n));
                    let (mut wr, mut wi) = (Matrix::zeros(nao, n), Matrix::zeros(nao, n));
                    for (col, &i) in filled.iter().enumerate() {
                        let f = fractions[i] * self.capacity;
                        for mu in 0..nao {
                            let (re, im) = (e.vectors_re[(mu, i)], e.vectors_im[(mu, i)]);
                            cr[(mu, col)] = re;
                            ci[(mu, col)] = im;
                            wr[(mu, col)] = f * re;
                            wi[(mu, col)] = f * im;
                        }
                    }
                    // `(W_r + iW_i)(C_r − iC_i)ᵀ`.
                    let mut re = wr.matmul_transpose_seq(&cr);
                    wi.matmul_transpose_acc_seq(&ci, &mut re, 1.0);
                    let mut im = wi.matmul_transpose_seq(&cr);
                    wr.matmul_transpose_acc_seq(&ci, &mut im, -1.0);
                    CMatrix { n: nao, re, im }
                })
                .collect();

            out.density.push(self.real_space(&pk));
            out.fractions.push(occ.fractions);
            out.pk.push(pk);
        }
        Ok(out)
    }

    /// `P(0,T) = Σ_k w_k Re[e^{−ik·T} P(k)]`.
    fn real_space(&self, pk: &[CMatrix]) -> RealSpaceBlocks {
        let translations = &self.core.translations;
        let mut density = RealSpaceBlocks::zeros(translations, self.basis.nao);
        density
            .blocks
            .par_iter_mut()
            .zip(translations)
            .for_each(|(block, t)| {
                for (k, p) in self.k_points.iter().zip(pk) {
                    let (c, s) = k.phase(*t);
                    let (c, s) = (k.weight * c, k.weight * s);
                    let parts = p.re.as_slice().iter().zip(p.im.as_slice());
                    for (out, (re, im)) in block.as_mut_slice().iter_mut().zip(parts) {
                        *out += c * re + s * im;
                    }
                }
            });
        density
    }

    /// The Fock matrix and the energy of a density.
    fn assess(&self, from: Filled) -> Result<State> {
        let mut total = from.density[0].origin()?.clone();
        for channel in &from.density[1..] {
            for (t, v) in total
                .as_mut_slice()
                .iter_mut()
                .zip(channel.origin()?.as_slice())
            {
                *t += v;
            }
        }
        let mut electronic = 0.0;
        let mut fk = Vec::with_capacity(from.density.len());
        for density in &from.density {
            let fock = {
                let _t = crate::timing::Timer::start("pbc:fock");
                build_realspace_fock(
                    self.core,
                    self.pairs,
                    &total,
                    density,
                    self.exchange_scale(),
                    self.basis,
                    self.molecule,
                    self.params,
                    self.long_range,
                )?
            };
            // `½ Σ_T P(0,T)·[H(0,T) + F(0,T)]`.
            electronic += 0.5 * (density.contract(self.core) + density.contract(&fock));
            let _t = crate::timing::Timer::start("pbc:bloch");
            fk.push(fock.bloch_sum_all(self.k_points));
        }
        // What pairs with the long-range shift of the Fock diagonal: see
        // `crate::fock::long_range_potential`.
        if let Some(d) = self.long_range {
            let v = crate::fock::long_range_potential_from_delta(
                self.molecule,
                self.basis,
                self.params,
                &d.delta,
                &total,
            )?;
            electronic +=
                crate::fock::long_range_energy_from_potential(self.molecule, self.params, &v)?;
            if let Some(s) = &d.surface {
                electronic += s.energy_offset(&s.potentials(&s.moments(&total)));
            }
        }
        let mut objective = electronic - from.entropy;
        if let Some(extra) = self.k_terms {
            for (channel, pk) in fk.iter_mut().zip(&from.pk) {
                for (((f, x), p), k) in channel.iter_mut().zip(extra).zip(pk).zip(self.k_points) {
                    objective += k.weight * x.real_trace_product(p);
                    add_scaled(f, 1.0, x);
                }
            }
        }
        if !objective.is_finite() {
            return Err(Am1Error::ScfDiverged { iterations: 0 });
        }
        Ok(State {
            density: from.density,
            pk: from.pk,
            fk,
            electronic,
            entropy: from.entropy,
            band_energy: from.band_energy,
            fermi_energy: from.fermi_energy,
            fractions: from.fractions,
            gap: from.gap,
            objective,
        })
    }

    /// `[F(k), P(k)]` scaled by `√w_k`, flattened, and its largest element without the scale.
    fn commutator(&self, s: &State) -> (Vec<f64>, f64) {
        let mut out = Vec::new();
        let mut largest = 0.0_f64;
        for (fk, pk) in s.fk.iter().zip(&s.pk) {
            let parts: Vec<(Vec<f64>, f64)> = fk
                .par_iter()
                .zip(pk)
                .zip(self.k_points)
                .map(|((f, p), k)| {
                    let mut re = f.re.matmul_seq(&p.re);
                    f.im.matmul_acc_seq(&p.im, &mut re, -1.0);
                    let mut im = f.re.matmul_seq(&p.im);
                    f.im.matmul_acc_seq(&p.re, &mut im, 1.0);
                    // `FP − (FP)†`: antisymmetric real part, symmetric imaginary part.
                    let n = f.n;
                    let w = k.weight.sqrt();
                    let mut flat = Vec::with_capacity(n * (n + 1));
                    let mut largest = 0.0_f64;
                    for i in 0..n {
                        for j in 0..=i {
                            let a = re[(i, j)] - re[(j, i)];
                            let b = im[(i, j)] + im[(j, i)];
                            largest = largest.max(a.hypot(b));
                            flat.push(w * a);
                            flat.push(w * b);
                        }
                    }
                    (flat, largest)
                })
                .collect();
            for (flat, l) in parts {
                out.extend(flat);
                largest = largest.max(l);
            }
        }
        (out, largest)
    }

    /// Find a stable self-consistent state from `guess`.
    ///
    /// Open shells and small gaps are searched from several starts, for the reasons and by the
    /// recipe given at [`crate::scf_engine::solve`]. A lone radical in a wide cell has to come out
    /// as it does without the cell.
    pub fn solve(&self, guess: Vec<RealSpaceBlocks>, controls: &Controls) -> Result<Outcome> {
        let best = self.descend(guess.clone(), controls, None);
        let shared = |b: &Outcome| {
            b.state
                .fractions
                .iter()
                .flatten()
                .any(|f| *f > 1.0e-6 && *f < 1.0 - 1.0e-6)
        };
        let patient = controls.check_stability && controls.max_iter >= 25;
        let mesh = self.k_points.len() > 1;
        let lost = best.as_ref().map_or(true, |b| !b.converged);
        // One that does not converge may well do so from somewhere else.
        let best = if patient && (lost || mesh && best.as_ref().is_ok_and(shared)) {
            let found = self.solve_metal(best, guess.clone(), controls);
            if mesh || self.electrons.len() == 1 && !found.as_ref().is_ok_and(|b| b.converged) {
                return found;
            }
            found
        } else if patient && mesh && self.cheap() {
            // The state may still lie above the one without smearing, of which more is asked.
            let (gently, _) = self.after_unsmeared(&guess, controls)?;
            match (best, gently) {
                (Ok(b), Some(g)) if g.state.objective < b.state.objective - SAME_STATE => Ok(g),
                (best, _) => best,
            }
        } else {
            best
        };
        let search = controls.check_stability
            && controls.max_iter >= 25
            && best.as_ref().map_or(true, |b| self.ambiguous(&b.state));
        if !search {
            return best;
        }
        let size = self.size();
        let moves = crate::scf_engine::moves(self.electrons.len(), size);
        // Over a mesh the time that they take is better spent on more k points.
        let channels = if self.k_points.len() == 1 {
            self.electrons.len()
        } else {
            1
        };
        let scrambles = crate::scf_engine::scrambles(size, channels);
        crate::scf_engine::search_lower(
            best,
            (scrambles, moves.len()),
            |b: &Outcome| b.converged.then_some(b.state.objective),
            |seed, known| self.descend(self.scrambled(&guess, seed, 1.0)?, controls, known),
            |b, k, seed, known| {
                let start = self.excited(&b.state, &moves[k]).transpose()?;
                Some(
                    start
                        .and_then(|p| self.scrambled(&p, seed, 0.05))
                        .and_then(|p| self.descend(p, controls, known)),
                )
            },
        )
    }

    fn filled_as(&self, filling: Filling) -> Cycle<'_> {
        Cycle {
            filling,
            electrons: self.electrons.clone(),
            ..*self
        }
    }

    /// Whether a run costs so little that many are nothing to worry about.
    fn cheap(&self) -> bool {
        self.basis.nao * self.k_points.len() <= CHEAP_CELL
    }

    /// The state that follows from the lowest one without smearing, if that converges, and its density
    /// to start from in other ways. Nothing where there is no smearing.
    #[allow(clippy::type_complexity)]
    fn after_unsmeared(
        &self,
        guess: &[RealSpaceBlocks],
        controls: &Controls,
    ) -> Result<(Option<Outcome>, Vec<Vec<RealSpaceBlocks>>)> {
        if self.filling == Filling::Aufbau {
            return Ok((None, Vec::new()));
        }
        let Ok(s) = self
            .filled_as(Filling::Aufbau)
            .solve(guess.to_vec(), controls)
        else {
            crate::interrupt::check()?;
            return Ok((None, Vec::new()));
        };
        let gentle = Controls {
            gentle: true,
            ..*controls
        };
        let from = s.state.density;
        let end = self.descend(from.clone(), &gentle, None).ok();
        Ok((end.filter(|s| s.converged), vec![from]))
    }

    /// The lowest state of a metal, or of what smearing makes into one.
    ///
    /// The stability analysis is for full and empty bands, so there is none here. But the free
    /// energy of the lowest state cannot rise with the temperature, and when a gap closes over the
    /// mesh, the SCF often stops at a metallic state above the insulating one that it finds without
    /// any smearing. So that one is a start as well, next to scrambled densities and to
    /// hotter states, which have fewer minima to stop at. What does not converge at all is given the
    /// same starts.
    fn solve_metal(
        &self,
        mut best: Result<Outcome>,
        guess: Vec<RealSpaceBlocks>,
        controls: &Controls,
    ) -> Result<Outcome> {
        let filled_as = |filling| self.filled_as(filling);
        // The different states that have come up, the lowest first.
        let mut known: Vec<State> = Vec::new();
        let (gently, mut starts) = self.after_unsmeared(&guess, controls)?;
        // Minima come up as often as they are wide. A cell so small that a run costs nothing is started
        // over until the lowest has been come upon several times; in a large one a few have to do.
        let cheap = self.cheap();
        let (hot_starts, most) = if cheap {
            (&HOT_STARTS[..], MOST_METAL_STARTS)
        } else {
            (&HOT_STARTS[..2], METAL_STARTS)
        };
        for &kt in hot_starts {
            let hot = filled_as(Filling::Fermi { kt });
            if let Ok(s) = hot.run_from(guess.clone(), controls) {
                starts.push(s.state.density);
            }
        }
        if cheap {
            for k in 0..FILLED_IN_TURN {
                starts.push(self.atoms_filled_in_turn(&guess, k)?);
            }
        }
        let token = crate::interrupt::Token::current();
        let from_each = |starts: Vec<Vec<RealSpaceBlocks>>| -> Vec<Outcome> {
            let run = |start| token.scope(|| self.descend(start, controls, None));
            let ends: Vec<Result<Outcome>> = match cheap {
                true => starts.into_par_iter().map(run).collect(),
                false => starts.into_iter().map(run).collect(),
            };
            ends.into_iter().flatten().filter(|s| s.converged).collect()
        };
        let mut keep = |ends: Vec<Outcome>, known: &mut Vec<State>| -> Result<f64> {
            for next in ends {
                let e = next.state.objective;
                if !known.iter().any(|s| (s.objective - e).abs() < SAME_STATE) {
                    let at = known.partition_point(|s| s.objective < e);
                    known.insert(at, next.state.clone());
                }
                let lower = best.as_ref().map_or(true, |b| {
                    !b.converged || next.state.objective < b.state.objective - SAME_STATE
                });
                if lower {
                    best = Ok(next);
                }
            }
            crate::interrupt::check()?;
            let lowest = best.as_ref().ok().filter(|b| b.converged);
            Ok(lowest.map_or(f64::INFINITY, |b| b.state.objective + SAME_STATE))
        };
        keep(gently.into_iter().collect(), &mut known)?;
        keep(from_each(starts), &mut known)?;
        // Where the scrambled ones ended. The others are no sample: they often all end alike.
        let mut energies: Vec<f64> = Vec::new();
        let mut seed = 0;
        while seed < most {
            let batch = seed..most.min(seed + METAL_BATCH);
            seed = batch.end;
            let starts = batch
                .map(|k| self.scrambled(&guess, k, NOISE[k as usize % NOISE.len()]))
                .collect::<Result<_>>()?;
            let ends = from_each(starts);
            energies.extend(ends.iter().map(|s| s.state.objective));
            let lowest = keep(ends, &mut known)?;
            if energies.iter().filter(|e| **e < lowest).count() >= CONFIRMED {
                break;
            }
        }
        // Then the electrons of the lowest metals so far, shared out among the bands.
        let mut done: Vec<f64> = Vec::new();
        while cheap && done.len() < MOST_METALS {
            let new = |s: &&State| {
                let same = |e: &f64| (e - s.objective).abs() < SAME_STATE;
                !whole(&s.fractions) && !done.iter().any(same)
            };
            let Some(metal) = known.iter().find(new) else {
                break;
            };
            done.push(metal.objective);
            let starts = self.shared_out(metal)?;
            let starts = starts
                .iter()
                .zip(0..)
                .map(|(p, k)| self.scrambled(p, k, 0.05));
            let starts = starts.collect::<Result<_>>()?;
            keep(from_each(starts), &mut known)?;
        }
        let moves = crate::scf_engine::moves(self.electrons.len(), self.size());
        // And electrons moved between the bands next to the Fermi level, at every k point alike.
        crate::scf_engine::search_lower(
            best,
            (0, moves.len()),
            |b: &Outcome| b.converged.then_some(b.state.objective),
            |_, _| unreachable!("no scrambled starts were asked for"),
            |b, k, seed, known| {
                let start = self.excited(&b.state, &moves[k]).transpose()?;
                Some(
                    start
                        .and_then(|p| self.scrambled(&p, seed, 0.05))
                        .and_then(|p| self.descend(p, controls, known)),
                )
            },
        )
    }

    /// The number of orbitals as [`crate::scf_engine::moves`] wants it: the long search is for
    /// molecules of two or three atoms, and one in a wide cell is one.
    fn size(&self) -> usize {
        match self.k_points.len() {
            1 => self.basis.nao,
            _ => usize::MAX,
        }
    }

    /// Whether other states may lie below this one: an open shell, or a small gap that is not the
    /// absence of one. A band crossing the Fermi level over the zone is a metal, and that is that.
    fn ambiguous(&self, s: &State) -> bool {
        let partial = s
            .fractions
            .iter()
            .flatten()
            .any(|f| f.min(1.0 - f) > 1.0e-6);
        self.electrons.len() == 2
            || (s.gap < search_gap(self.size()) && !(partial && self.k_points.len() > 1))
    }

    /// The densities of `s` with electrons moved from band to band, at every k point that has the
    /// bands. `None` if none has.
    fn excited(&self, s: &State, moves: &[Move]) -> Result<Option<Vec<RealSpaceBlocks>>> {
        let mut density = s.density.clone();
        let mut any = false;
        for &(c, from, to) in moves {
            let of = s.fractions[c].chunks(self.basis.nao);
            let full: Vec<usize> = of.map(|f| f.iter().filter(|f| **f > 0.5).count()).collect();
            let mut pk = s.pk[c].clone();
            any |= self.move_electrons(&mut pk, &s.fk[c], &full, from, to)?;
            density[c] = self.real_space(&pk);
        }
        Ok(any.then_some(density))
    }

    /// The densities of `s` with the electrons that some bands share given to a few of these whole, in
    /// every way that comes out even, nearest to how they are shared first.
    ///
    /// Bands that meet at the Fermi level share their electrons in a metal. Often there is a lower
    /// state in which some of them are full and the others empty, so that a gap opens, and it is as
    /// good a state of the metal: it has no gap but for the k points that were not sampled.
    fn shared_out(&self, s: &State) -> Result<Vec<Vec<RealSpaceBlocks>>> {
        let nao = self.basis.nao;
        // Channel, k point and band: those that share electrons, and the next ones up and down.
        let mut near: Vec<(bool, f64, (usize, usize, usize))> = Vec::new();
        let mut bands: Vec<Vec<CEigen>> = Vec::new();
        for (c, fk) in s.fk.iter().enumerate() {
            let of: Vec<CEigen> = fk.iter().map(hermitian_eigen).collect::<Result<_>>()?;
            for (k, e) in of.iter().enumerate() {
                for (band, level) in e.values.iter().enumerate() {
                    let f = s.fractions[c][k * nao + band];
                    let full = f.min(1.0 - f) < 1.0e-6;
                    near.push((full, (level - s.fermi_energy).abs(), (c, k, band)));
                }
            }
            bands.push(of);
        }
        near.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        if near.get(MOST_SHARED).is_some_and(|x| !x.0) {
            return Ok(Vec::new());
        }
        let partial: Vec<_> = near.iter().take(MOST_SHARED).map(|x| x.2).collect();
        let share = |&(c, k, band): &(usize, usize, usize)| s.fractions[c][k * nao + band];
        let weight = |&(_, k, _): &(usize, usize, usize)| self.k_points[k].weight;
        let mut ways: Vec<(f64, u32)> = Vec::new();
        for way in 0..1u32 << partial.len() {
            let mut left = vec![0.0; self.electrons.len()];
            let mut moved = 0.0;
            for (i, band) in partial.iter().enumerate() {
                let change = f64::from(way >> i & 1) - share(band);
                left[band.0] += weight(band) * change;
                moved += weight(band) * change.abs();
            }
            if left.iter().all(|x| x.abs() < 1.0e-6) {
                ways.push((moved, way));
            }
        }
        ways.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ways.truncate(MOST_WAYS);
        let start = |(_, way): (f64, u32)| {
            let mut pk = s.pk.clone();
            for (i, at @ &(c, k, band)) in partial.iter().enumerate() {
                let change = f64::from(way >> i & 1) - share(at);
                add_band(&mut pk[c][k], &bands[c][k], band, change * self.capacity);
            }
            pk.iter().map(|pk| self.real_space(pk)).collect()
        };
        Ok(ways.into_iter().map(start).collect())
    }

    /// Move the electrons of one band to another, counted from the highest of the `full` ones down
    /// and from the lowest of the others up. False where no k point has the two.
    fn move_electrons(
        &self,
        pk: &mut [CMatrix],
        fk: &[CMatrix],
        full: &[usize],
        from: usize,
        to: usize,
    ) -> Result<bool> {
        let mut any = false;
        for ((p, f), &n) in pk.iter_mut().zip(fk).zip(full) {
            let e = hermitian_eigen(f)?;
            let (occupied, empty) = e.values.split_at(n);
            let down = level(occupied.iter().rev().copied(), from);
            let (Some(down), Some(up)) = (down, level(empty.iter().copied(), to)) else {
                continue;
            };
            any = true;
            add_band(p, &e, n - 1 - down, -self.capacity);
            add_band(p, &e, n + up, self.capacity);
        }
        Ok(any)
    }

    /// A fixed perturbation of the densities inside the reference cell, repeated in every cell.
    fn scrambled(
        &self,
        densities: &[RealSpaceBlocks],
        seed: u64,
        amplitude: f64,
    ) -> Result<Vec<RealSpaceBlocks>> {
        let origins: Vec<Matrix> = densities
            .iter()
            .map(|d| d.origin().cloned())
            .collect::<Result<_>>()?;
        let scrambler = crate::scramble::Scrambler::new(self.molecule, self.basis);
        let mut out = densities.to_vec();
        for (d, m) in out
            .iter_mut()
            .zip(scrambler.scrambled(&origins, seed, amplitude))
        {
            *d.origin_mut()? = m;
        }
        if self.k_points.len() > 1 {
            self.scramble_bonds(&mut out, &scrambler, seed, amplitude);
        }
        Ok(out)
    }

    /// The same between a cell and the next ones: with one atom in the cell every bond is there.
    fn scramble_bonds(
        &self,
        densities: &mut [RealSpaceBlocks],
        scrambler: &crate::scramble::Scrambler,
        seed: u64,
        amplitude: f64,
    ) {
        let Some(cell) = &self.molecule.cell else {
            return;
        };
        let near = cell.shortest_translation().unwrap_or(0.0) * NEXT_CELLS;
        for (c, d) in densities.iter_mut().enumerate() {
            let sign = if c == 0 { 1.0 } else { -1.0 };
            let next: Vec<_> = (d.translations.iter().copied())
                .filter(|t| t.n > [0; 3] && cell.translation(*t).norm() < near)
                .collect();
            for (k, t) in next.into_iter().enumerate() {
                let seed = seed.wrapping_mul(64).wrapping_add(k as u64);
                let noise = scrambler.between_cells(self.basis.nao, seed, sign * amplitude);
                // `P(-T)` is the transpose of `P(T)`.
                for (t, noise) in [(t.negated(), noise.transpose()), (t, noise)] {
                    if let Some(block) = d.get_mut(t) {
                        let of = block.as_mut_slice().iter_mut().zip(noise.as_slice());
                        of.for_each(|(p, x)| *p += x);
                    }
                }
            }
        }
    }

    /// The `k`-th density of separate atoms with some p orbitals full and others empty.
    fn atoms_filled_in_turn(
        &self,
        densities: &[RealSpaceBlocks],
        k: usize,
    ) -> Result<Vec<RealSpaceBlocks>> {
        let scrambler = crate::scramble::Scrambler::new(self.molecule, self.basis);
        let share = self.capacity / 2.0;
        let mut atoms = scrambler.atoms_filled_in_turn(self.basis.nao, k);
        atoms.as_mut_slice().iter_mut().for_each(|p| *p *= share);
        let mut out = densities.to_vec();
        for d in &mut out {
            d.blocks.iter_mut().for_each(|b| b.as_mut_slice().fill(0.0));
            *d.origin_mut()? = atoms.clone();
        }
        self.scrambled(&out, k as u64, 0.05)
    }

    /// Iterate from a starting density.
    fn run_from(&self, guess: Vec<RealSpaceBlocks>, controls: &Controls) -> Result<Outcome> {
        let pk = guess
            .iter()
            .map(|p| p.bloch_sum_all(self.k_points))
            .collect();
        self.run(bare(guess, pk), controls, None)
    }

    /// Iterate from a starting density, and on from any saddle point that turns up.
    ///
    /// A state with the `known` energy has been examined before.
    fn descend(
        &self,
        guess: Vec<RealSpaceBlocks>,
        controls: &Controls,
        known: Option<f64>,
    ) -> Result<Outcome> {
        let mut best = self.run_from(guess, controls)?;
        let seen = known.is_some_and(|e| (e - best.state.objective).abs() < SAME_STATE);
        if !controls.check_stability || seen {
            return Ok(best);
        }
        for _ in 0..MAX_DESCENTS {
            if !best.converged {
                break;
            }
            let _t = crate::timing::Timer::start("pbc:stability");
            let lower = match self.descent_directions(&best.state)? {
                Verdict::Unknown => break,
                Verdict::Stable => {
                    best.stable = Some(true);
                    break;
                }
                Verdict::Unstable(curvature, starts) => {
                    // Unless it leads somewhere.
                    best.stable = Some(crate::scf_engine::is_flat(curvature));
                    let mut lower = None;
                    for start in starts {
                        let mut next = self.run(start, controls, Some(curvature))?;
                        if next.converged && next.state.objective < best.state.objective - 1.0e-7 {
                            next.iterations += best.iterations;
                            next.fallback.damped_passes += best.fallback.damped_passes;
                            next.fallback.minimized_passes += best.fallback.minimized_passes;
                            next.fallback.diis_resets += best.fallback.diis_resets;
                            next.fallback.descents = best.fallback.descents + 1;
                            lower = Some(next);
                            break;
                        }
                    }
                    lower
                }
            };
            match lower {
                Some(next) => best = next,
                None => break,
            }
        }
        Ok(best)
    }

    /// Whether a converged state is a minimum with respect to every lattice-periodic rotation of
    /// occupied into empty bands, and densities displaced downhill if it is not.
    ///
    /// The second derivative is the operator the `q = 0` response inverts. States with partly
    /// filled bands are not examined: rotations are then not the only variables.
    fn descent_directions(&self, s: &State) -> Result<Verdict> {
        let nao = self.basis.nao;
        // Per channel and k point: occupied and empty coefficients, and their energies.
        struct Bands {
            occ: (Matrix, Matrix),
            vir: (Matrix, Matrix),
            gaps: Vec<f64>,
        }
        let mut bands: Vec<Vec<Bands>> = Vec::new();
        for (fk, &electrons) in s.fk.iter().zip(&self.electrons) {
            let eigen = fk
                .par_iter()
                .map(hermitian_eigen)
                .collect::<Result<Vec<_>>>()?;
            let levels: Vec<Level> = eigen
                .iter()
                .zip(self.k_points)
                .flat_map(|(e, k)| {
                    e.values.iter().map(|&energy| Level {
                        energy,
                        weight: self.capacity * k.weight,
                    })
                })
                .collect();
            let occ = fill(&levels, electrons, self.filling)?;
            if occ.fractions.iter().any(|f| f.min(1.0 - f) > 1.0e-6) {
                return Ok(Verdict::Unknown);
            }
            let channel = eigen
                .iter()
                .enumerate()
                .map(|(ki, e)| {
                    // Ascending energies, so the filled bands come first.
                    let n = occ.fractions[ki * nao..(ki + 1) * nao]
                        .iter()
                        .filter(|f| **f > 0.5)
                        .count();
                    let part = |from: usize, to: usize| {
                        let take = |m: &Matrix| {
                            let mut out = Matrix::zeros(nao, to - from);
                            for i in 0..nao {
                                for j in from..to {
                                    out[(i, j - from)] = m[(i, j)];
                                }
                            }
                            out
                        };
                        (take(&e.vectors_re), take(&e.vectors_im))
                    };
                    let gaps = (n..nao)
                        .flat_map(|v| (0..n).map(move |o| (v, o)))
                        .map(|(v, o)| e.values[v] - e.values[o])
                        .collect();
                    Bands {
                        occ: part(0, n),
                        vir: part(n, nao),
                        gaps,
                    }
                })
                .collect();
            bands.push(channel);
        }
        let smallest = bands
            .iter()
            .flatten()
            .flat_map(|b| &b.gaps)
            .fold(f64::INFINITY, |m, g| m.min(*g));
        // Over a mesh that is worth what it saves. At one k point the cell may hold a molecule, and
        // has to come out as the molecular code has it.
        let wide = self.electrons.len() == 1 && smallest > search_gap(self.size());
        if wide && self.k_points.len() > 1 {
            return Ok(Verdict::Stable);
        }

        // Real and imaginary parts of `√w_k U(k)`, one after the other; the scale makes the plain
        // dot product the right one.
        let diag: Vec<f64> = bands
            .iter()
            .flatten()
            .flat_map(|b| b.gaps.iter().chain(&b.gaps).copied())
            .collect();
        if diag.is_empty() {
            return Ok(Verdict::Stable);
        }
        // `C_v U` for every channel and k point.
        let turn = |x: &[f64]| -> Vec<Vec<(Matrix, Matrix)>> {
            let mut at = 0;
            bands
                .iter()
                .map(|channel| {
                    channel
                        .iter()
                        .zip(self.k_points)
                        .map(|(b, k)| {
                            let (nv, no) = (b.vir.0.cols, b.occ.0.cols);
                            let mut take = || {
                                let scale = 1.0 / k.weight.sqrt();
                                let part = x[at..at + nv * no].iter().map(|v| v * scale);
                                at += nv * no;
                                Matrix::from_row_major(nv, no, part.collect())
                            };
                            let (re, im) = (take(), take());
                            let mut a = b.vir.0.matmul_seq(&re);
                            b.vir.1.matmul_acc_seq(&im, &mut a, -1.0);
                            let mut c = b.vir.0.matmul_seq(&im);
                            b.vir.1.matmul_acc_seq(&re, &mut c, 1.0);
                            (a, c)
                        })
                        .collect()
                })
                .collect()
        };
        let zero = RealSpaceBlocks::zeros(&self.core.translations, nao);
        let apply = |x: &[f64]| -> Result<Vec<f64>> {
            let densities: Vec<RealSpaceBlocks> = turn(x)
                .iter()
                .zip(&bands)
                .map(|(turned, channel)| {
                    let pk: Vec<CMatrix> = turned
                        .iter()
                        .zip(channel)
                        .map(|(t, b)| {
                            // `f (C_v U C_o† + h.c.)`
                            let mut re = t.0.matmul_transpose_seq(&b.occ.0);
                            t.1.matmul_transpose_acc_seq(&b.occ.1, &mut re, 1.0);
                            let mut im = t.1.matmul_transpose_seq(&b.occ.0);
                            t.0.matmul_transpose_acc_seq(&b.occ.1, &mut im, -1.0);
                            let mut p = CMatrix::zeros(nao);
                            for i in 0..nao {
                                for j in 0..nao {
                                    p.re[(i, j)] = self.capacity * (re[(i, j)] + re[(j, i)]);
                                    p.im[(i, j)] = self.capacity * (im[(i, j)] - im[(j, i)]);
                                }
                            }
                            p
                        })
                        .collect();
                    self.real_space(&pk)
                })
                .collect();
            let mut total = densities[0].clone();
            for extra in &densities[1..] {
                total.add_assign(extra);
            }
            let mut out: Vec<f64> = x.iter().zip(&diag).map(|(a, d)| a * d).collect();
            let mut at = 0;
            for (density, channel) in densities.iter().zip(&bands) {
                let fock = build_realspace_fock(
                    &zero,
                    self.pairs,
                    total.origin()?,
                    density,
                    self.exchange_scale(),
                    self.basis,
                    self.molecule,
                    self.params,
                    None,
                )?;
                let fock = crate::pbc::hessian::add_response_long_range(
                    fock,
                    self.molecule,
                    self.basis,
                    self.long_range,
                    &total,
                )?;
                let fk = fock.bloch_sum_all(self.k_points);
                for ((f, b), k) in fk.iter().zip(channel).zip(self.k_points) {
                    // `C_v† F C_o`
                    let mut t = f.re.matmul_seq(&b.occ.0);
                    f.im.matmul_acc_seq(&b.occ.1, &mut t, -1.0);
                    let mut u = f.re.matmul_seq(&b.occ.1);
                    f.im.matmul_acc_seq(&b.occ.0, &mut u, 1.0);
                    let mut re = b.vir.0.transpose_matmul_seq(&t);
                    b.vir.1.transpose_matmul_acc_seq(&u, &mut re, 1.0);
                    let mut im = b.vir.0.transpose_matmul_seq(&u);
                    b.vir.1.transpose_matmul_acc_seq(&t, &mut im, -1.0);
                    for v in re.as_slice().iter().chain(im.as_slice()) {
                        out[at] += k.weight.sqrt() * v;
                        at += 1;
                    }
                }
            }
            Ok(out)
        };
        let Some((curvature, mode)) = crate::scf_engine::lowest_mode(&diag, !wide, apply)? else {
            return Ok(Verdict::Stable);
        };
        let turned = turn(&mode);
        let largest = crate::optimizer::max_abs(
            turned
                .iter()
                .flatten()
                .flat_map(|(re, im)| re.as_slice().iter().chain(im.as_slice()).copied()),
        );

        let mut trials = Vec::new();
        for angle in FAR.into_iter().chain(NEAR) {
            if NEAR[0] == angle && !trials.is_empty() {
                break;
            }
            let mut density = Vec::new();
            let mut pk = Vec::new();
            for (turned, channel) in turned.iter().zip(&bands) {
                let p: Vec<CMatrix> = turned
                    .iter()
                    .zip(channel)
                    .map(|(t, b)| {
                        let mut occ = b.occ.clone();
                        for (o, t) in [(&mut occ.0, &t.0), (&mut occ.1, &t.1)] {
                            for (o, t) in o.as_mut_slice().iter_mut().zip(t.as_slice()) {
                                *o += angle / largest * t;
                            }
                        }
                        projector(occ, self.capacity)
                    })
                    .collect();
                density.push(self.real_space(&p));
                pk.push(p);
            }
            let start = self.assess(bare(density, pk))?;
            if start.objective < s.objective {
                trials.push((start.objective, bare(start.density, start.pk)));
            }
        }
        trials.sort_by(|a, b| a.0.total_cmp(&b.0));
        let trials = trials.into_iter().map(|t| t.1).collect();
        Ok(Verdict::Unstable(curvature, trials))
    }

    /// One descent, from `start`. After a saddle point, given by its curvature, the energy is kept
    /// from rising at first, which is what leaves it behind.
    fn run(&self, start: Filled, controls: &Controls, saddle: Option<f64>) -> Result<Outcome> {
        let trace = std::env::var("AM1_SCF_TRACE").is_ok_and(|v| v != "0");
        crate::interrupt::check()?;
        let mut at = self.assess(start)?;
        let mut iteration = 0;
        // The commutator at which direct minimization hands back to DIIS.
        let mut polish = 2.0e-2_f64;
        if let Some(curvature) = saddle {
            let budget = controls.max_iter.min(MINIMIZER_PASSES);
            // Beside a shallow one the commutator is small from the start.
            let goal = polish
                .min(0.05 * curvature.abs())
                .max(100.0 * controls.p_tol);
            (at, iteration) = self.minimize(at, goal, budget)?;
        }
        let mut next_fock = at.fk.clone();
        let mut history: Vec<Pass> = Vec::new();
        let mut recent: Vec<f64> = Vec::new();
        let mut fallback = ScfFallback::default();
        // The smallest commutator so far, and when it was found.
        let mut best = (f64::INFINITY, 0usize);
        // The running mixture of optimal damping, and the passes it has left.
        let mut damped: Option<(Pass, usize)> = controls.gentle.then(|| {
            let start = Pass {
                pk: at.pk.clone(),
                fk: at.fk.clone(),
                objective: at.objective,
                error: Vec::new(),
            };
            (start, DAMPED_PASSES)
        });

        while iteration < controls.max_iter {
            crate::interrupt::check()?;
            iteration += 1;
            let state = self.assess(self.occupy(&next_fock)?).map_err(|e| match e {
                Am1Error::ScfDiverged { .. } => Am1Error::ScfDiverged {
                    iterations: iteration,
                },
                e => e,
            })?;
            let (error, largest) = self.commutator(&state);
            let de = (state.electronic - at.electronic).abs();
            let dp = largest_change(&at.density, &state.density);
            if trace {
                eprintln!(
                    "[am1 pbc scf] iter {iteration:4}  E {:.12}  dE {de:.3e}  dP {dp:.3e}  \
                     [F,P] {largest:.3e}  {}",
                    state.electronic,
                    match &damped {
                        Some((_, left)) => format!("damped, {left} left"),
                        None => format!("diis {}", history.len()),
                    }
                );
            }
            let previous = std::mem::replace(&mut at, state);
            drop(previous);
            // A soft direction, like the turning of a lobe about an axis that hardly minds, can keep
            // the density moving when the energy has long stopped: that is converged too.
            recent.push(at.electronic);
            if recent.len() > SETTLED_PASSES {
                recent.remove(0);
            }
            let span = recent.iter().fold(f64::NEG_INFINITY, |m, e| m.max(*e))
                - recent.iter().fold(f64::INFINITY, |m, e| m.min(*e));
            let settled = recent.len() == SETTLED_PASSES
                && span < controls.e_tol
                && largest < 1.0e3 * controls.p_tol;
            if settled
                || de < controls.e_tol && dp < controls.p_tol && largest < 100.0 * controls.p_tol
            {
                return Ok(Outcome {
                    state: at,
                    converged: true,
                    iterations: iteration,
                    fallback,
                    stable: None,
                });
            }
            if largest < 0.5 * best.0 {
                best = (largest, iteration);
            }

            // Plain linear mixing, for whoever asks for it.
            if controls.history < 2 {
                for (f, new) in next_fock.iter_mut().flatten().zip(at.fk.iter().flatten()) {
                    scale(f, 1.0 - controls.mixing);
                    add_scaled(f, controls.mixing, new);
                }
                continue;
            }

            let pass = Pass {
                pk: at.pk.clone(),
                fk: at.fk.clone(),
                objective: at.objective,
                error,
            };
            if let Some((mixture, left)) = damped.take() {
                let mixture = self.damp(mixture, &pass);
                next_fock = mixture.fk.clone();
                fallback.damped_passes += 1;
                if left > 1 {
                    damped = Some((mixture, left - 1));
                } else {
                    best = (f64::INFINITY, iteration);
                }
                continue;
            }
            if controls.adaptive && iteration - best.1 > PATIENCE && whole(&at.fractions) {
                let budget = (controls.max_iter - iteration).min(MINIMIZER_PASSES);
                let (state, passes) = self.minimize(at, polish, budget)?;
                at = state;
                iteration += passes;
                polish *= 0.02;
                fallback.minimized_passes += passes;
                fallback.diis_resets += 1;
                next_fock = at.fk.clone();
                history.clear();
                best = (f64::INFINITY, iteration);
                continue;
            }
            if controls.adaptive && iteration - best.1 > PATIENCE {
                // Start the damping from the lowest energy in hand.
                history.push(pass);
                let lowest = (0..history.len())
                    .min_by(|&a, &b| history[a].objective.total_cmp(&history[b].objective))
                    .unwrap_or(0);
                let start = history.swap_remove(lowest);
                history.clear();
                next_fock = start.fk.clone();
                let passes = DAMPED_PASSES << fallback.diis_resets.min(6);
                damped = Some((start, passes));
                fallback.diis_resets += 1;
                continue;
            }
            if history.len() == controls.history {
                history.remove(0);
            }
            history.push(pass);
            let coefficients = if largest > PULAY_SWITCH {
                self.interpolate(&history)
            } else {
                extrapolate(&history)
            };
            next_fock = match coefficients {
                Some(c) => combine(&history, &c),
                None => at.fk.clone(),
            };
        }
        if at.fractions.is_empty() {
            // The minimizer had the last word. Whoever goes on from here asks for the bands.
            let bands = self.occupy(&at.fk)?;
            at.fractions = bands.fractions;
            at.gap = bands.gap;
            at.band_energy = bands.band_energy;
            at.fermi_energy = bands.fermi_energy;
        }
        Ok(Outcome {
            state: at,
            converged: false,
            iterations: iteration.min(controls.max_iter),
            fallback,
            stable: None,
        })
    }

    /// Minimize the energy over the occupied bands themselves, starting from those of `s`, until
    /// the commutator is below `goal`, the energy no longer resolves the steps, or `budget` Fock
    /// matrices have been built. Returns the last state and how many were.
    ///
    /// Each round writes the occupied space at `k` as `O + V x(k)` over fixed semicanonical
    /// blocks, which is exact at any `x`, and starts over when `x` has grown.
    fn minimize(&self, s: State, goal: f64, budget: usize) -> Result<(State, usize)> {
        let nao = self.basis.nao;
        /// Occupied and empty orbitals at one k point of one channel, and `√w` of the point.
        struct Frame {
            occ: Pair,
            vir: Pair,
            root: f64,
        }
        let mut at = s;
        let mut passes = 0;
        let mut stalled = 0;
        while passes < budget && stalled < 2 {
            crate::interrupt::check()?;
            if self.commutator(&at).1 < goal {
                break;
            }
            let started = at.objective;
            let mut frames: Vec<Vec<Frame>> = Vec::new();
            let mut inverse_gap = Vec::new();
            for (fk, pk) in at.fk.iter().zip(&at.pk) {
                let mut channel = Vec::new();
                for ((f, p), k) in fk.iter().zip(pk).zip(self.k_points) {
                    let e = hermitian_eigen(p)?;
                    let n = e
                        .values
                        .iter()
                        .filter(|v| **v < 0.5 * self.capacity)
                        .count();
                    let f = (f.re.clone(), f.im.clone());
                    let all = (e.vectors_re, e.vectors_im);
                    let (vir, ev) = semicanonical(&columns(&all, 0, n), &f)?;
                    let (occ, eo) = semicanonical(&columns(&all, n, nao), &f)?;
                    // Real parts, then imaginary parts. Shifted, so that an inverted pair still
                    // gets a positive curvature.
                    for _ in 0..2 {
                        for v in &ev {
                            inverse_gap.extend(eo.iter().map(|o| 1.0 / ((v - o).max(0.0) + 0.5)));
                        }
                    }
                    channel.push(Frame {
                        occ,
                        vir,
                        root: k.weight.sqrt(),
                    });
                }
                frames.push(channel);
            }
            // `O + V x`, and `x`, for scaled variables.
            let place = |x: &[f64]| -> Vec<Vec<Pair>> {
                let mut from = 0;
                frames
                    .iter()
                    .map(|channel| {
                        channel
                            .iter()
                            .map(|frame| {
                                let (nv, no) = (frame.vir.0.cols, frame.occ.0.cols);
                                let mut take = || {
                                    let part = &x[from..from + nv * no];
                                    from += nv * no;
                                    let part = part.iter().map(|v| v / frame.root).collect();
                                    Matrix::from_row_major(nv, no, part)
                                };
                                let mut y = product(&frame.vir, &(take(), take()));
                                for (y, o) in [(&mut y.0, &frame.occ.0), (&mut y.1, &frame.occ.1)] {
                                    for (y, o) in y.as_mut_slice().iter_mut().zip(o.as_slice()) {
                                        *y += o;
                                    }
                                }
                                y
                            })
                            .collect()
                    })
                    .collect()
            };
            let state_of = |y: Vec<Vec<Pair>>| -> Result<State> {
                let pk: Vec<Vec<CMatrix>> = y
                    .into_iter()
                    .map(|c| c.into_iter().map(|y| projector(y, self.capacity)).collect())
                    .collect();
                self.assess(bare(pk.iter().map(|p| self.real_space(p)).collect(), pk))
            };
            // `∂E/∂x* = V† (1 − P) F Y (Y†Y)⁻¹`, up to `2 × capacity`.
            let gradient = |x: &[f64], s: &State| -> Result<Vec<f64>> {
                let mut out = Vec::with_capacity(x.len());
                for (c, (channel, y)) in frames.iter().zip(place(x)).enumerate() {
                    for (k, (frame, y)) in channel.iter().zip(y).enumerate() {
                        let f = (s.fk[c][k].re.clone(), s.fk[c][k].im.clone());
                        let p = (s.pk[c][k].re.clone(), s.pk[c][k].im.clone());
                        let mut fy = product(&f, &y);
                        let pfy = product(&p, &fy);
                        for (a, b) in [(&mut fy.0, &pfy.0), (&mut fy.1, &pfy.1)] {
                            for (a, b) in a.as_mut_slice().iter_mut().zip(b.as_slice()) {
                                *a -= b / self.capacity;
                            }
                        }
                        let g = product(&adjoint_product(&frame.vir, &fy), &inverse_overlap(&y)?);
                        for v in g.0.as_slice().iter().chain(g.1.as_slice()) {
                            out.push(frame.root * v);
                        }
                    }
                }
                Ok(out)
            };
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

            let mut x = vec![0.0; inverse_gap.len()];
            let mut g = gradient(&x, &at)?;
            let mut pairs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
            let mut stretch = 1.0_f64;
            for _ in 0..25 {
                let mut d = crate::scf_engine::two_loop(&g, &pairs, &inverse_gap);
                if dot(&d, &g) >= 0.0 {
                    pairs.clear();
                    d = crate::scf_engine::two_loop(&g, &pairs, &inverse_gap);
                }
                let slope = 2.0 * self.capacity * dot(&d, &g);
                let largest = crate::optimizer::max_abs(d.iter().copied());
                let mut length = (0.6 / largest.max(1.0e-300)).min(stretch);
                let mut accepted = false;
                for _ in 0..12 {
                    let trial: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + length * b).collect();
                    let next = state_of(place(&trial))?;
                    passes += 1;
                    let noise = 1.0e-12 * at.objective.abs().max(1.0);
                    if next.objective <= at.objective + 1.0e-4 * length * slope + noise {
                        let gt = gradient(&trial, &next)?;
                        let step: Vec<f64> = trial.iter().zip(&x).map(|(a, b)| a - b).collect();
                        let change: Vec<f64> = gt.iter().zip(&g).map(|(a, b)| a - b).collect();
                        let curvature = dot(&step, &change);
                        if curvature > 1.0e-10 * dot(&change, &change).max(1.0e-300) {
                            pairs.push((step, change, 1.0 / curvature));
                            if pairs.len() > 12 {
                                pairs.remove(0);
                            }
                            stretch = 1.0;
                        } else {
                            pairs.clear();
                            stretch = (4.0 * stretch).min(1.0e6);
                        }
                        (x, g, at) = (trial, gt, next);
                        accepted = true;
                        break;
                    }
                    length *= 0.35;
                }
                if !accepted || passes >= budget || self.commutator(&at).1 < goal {
                    break;
                }
                if x.iter().any(|v| v.abs() > 0.7) {
                    break;
                }
            }
            let resolved = 1.0e-11 * at.objective.abs().max(1.0);
            stalled = if at.objective < started - resolved {
                0
            } else {
                stalled + 1
            };
        }
        Ok((at, passes))
    }

    /// EDIIS: the mixture `Σ c_i P_i`, `c ≥ 0`, `Σ c = 1`, of lowest energy.
    ///
    /// `E(Σ c_i P_i) = Σ c_i E_i − ¼ Σ_ij c_i c_j tr[(P_i − P_j)(F_i − F_j)]`, exactly. The
    /// entropy is concave, so putting it in through the `E_i` makes the bound one from above.
    fn interpolate(&self, history: &[Pass]) -> Option<Vec<f64>> {
        let n = history.len();
        if n < 2 {
            return None;
        }
        let gram: Vec<Vec<f64>> = history
            .iter()
            .map(|a| history.iter().map(|b| self.trace(&a.pk, &b.fk)).collect())
            .collect();
        // `solve_adiis_simplex` minimizes `2 d·c + c·s·c`.
        let lowest = history
            .iter()
            .map(|p| p.objective)
            .fold(f64::INFINITY, f64::min);
        let d: Vec<f64> = history
            .iter()
            .map(|p| 0.5 * (p.objective - lowest))
            .collect();
        let s: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| -0.25 * (gram[i][i] - gram[i][j] - gram[j][i] + gram[j][j]))
                    .collect()
            })
            .collect();
        Some(crate::scf_engine::solve_adiis_simplex(&d, &s))
    }

    /// Move the running mixture to the lowest point on the line towards a new density.
    fn damp(&self, mut mixture: Pass, new: &Pass) -> Pass {
        let to_new = self.trace(&new.pk, &mixture.fk) - self.trace(&mixture.pk, &mixture.fk);
        let curvature =
            0.5 * (self.trace(&new.pk, &new.fk) - self.trace(&mixture.pk, &new.fk) - to_new);
        // `E(λ) = E(0) + λ slope + λ² curvature`, with `slope` fixed by the known end point so that
        // the entropy is in it.
        let slope = new.objective - mixture.objective - curvature;
        let step = if curvature > 0.0 {
            (-0.5 * slope / curvature).clamp(0.0, 1.0)
        } else if slope + curvature < 0.0 {
            1.0
        } else {
            0.0
        };
        for (into, from) in [(&mut mixture.pk, &new.pk), (&mut mixture.fk, &new.fk)] {
            for (a, b) in into.iter_mut().flatten().zip(from.iter().flatten()) {
                scale(a, 1.0 - step);
                add_scaled(a, step, b);
            }
        }
        mixture.objective += step * slope + step * step * curvature;
        mixture
    }
}

/// One entry of the history.
struct Pass {
    pk: Vec<Vec<CMatrix>>,
    fk: Vec<Vec<CMatrix>>,
    objective: f64,
    error: Vec<f64>,
}

/// Pulay's coefficients on the commutators.
fn extrapolate(history: &[Pass]) -> Option<Vec<f64>> {
    let gram: Vec<Vec<f64>> = history
        .par_iter()
        .map(|a| {
            history
                .iter()
                .map(|b| a.error.iter().zip(&b.error).map(|(x, y)| x * y).sum())
                .collect()
        })
        .collect();
    pulay_from_gram(&gram)
}

fn combine(history: &[Pass], c: &[f64]) -> Vec<Vec<CMatrix>> {
    let mut out: Vec<Vec<CMatrix>> = history[0]
        .fk
        .iter()
        .map(|ch| ch.iter().map(|m| CMatrix::zeros(m.n)).collect())
        .collect();
    for (pass, &c) in history.iter().zip(c) {
        for (o, f) in out.iter_mut().flatten().zip(pass.fk.iter().flatten()) {
            add_scaled(o, c, f);
        }
    }
    out
}

fn add_scaled(a: &mut CMatrix, c: f64, b: &CMatrix) {
    for (a, b) in [(&mut a.re, &b.re), (&mut a.im, &b.im)] {
        for (x, y) in a.as_mut_slice().iter_mut().zip(b.as_slice()) {
            *x += c * y;
        }
    }
}

/// Add `w |ψ⟩⟨ψ|` of one band.
fn add_band(p: &mut CMatrix, e: &CEigen, band: usize, w: f64) {
    for i in 0..p.n {
        let (a, b) = (e.vectors_re[(i, band)], e.vectors_im[(i, band)]);
        for j in 0..p.n {
            let (x, y) = (e.vectors_re[(j, band)], e.vectors_im[(j, band)]);
            p.add(i, j, w * (a * x + b * y), w * (b * x - a * y));
        }
    }
}

fn scale(a: &mut CMatrix, c: f64) {
    for part in [&mut a.re, &mut a.im] {
        part.as_mut_slice().iter_mut().for_each(|x| *x *= c);
    }
}

fn largest_change(a: &[RealSpaceBlocks], b: &[RealSpaceBlocks]) -> f64 {
    let blocks = |d: &[RealSpaceBlocks]| d.iter().map(|c| c.blocks.len()).sum::<usize>();
    debug_assert_eq!(blocks(a), blocks(b));
    crate::optimizer::max_abs(a.iter().zip(b).flat_map(|(a, b)| {
        a.blocks
            .iter()
            .zip(&b.blocks)
            .flat_map(|(a, b)| a.as_slice().iter().zip(b.as_slice()).map(|(x, y)| x - y))
    }))
}
