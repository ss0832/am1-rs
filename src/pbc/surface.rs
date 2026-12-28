// SPDX-License-Identifier: GPL-3.0-or-later

//! The lattice sum of the hybrid dipoles: what truncating the image list leaves out.
//!
//! An NDDO atom is a charge `q` and, through its s–p density, a **hybrid dipole** `μ`. Ewald
//! summation ([`crate::pbc::ewald`]) handles the charge–charge channel; the charge–dipole and
//! dipole–dipole channels are summed over the pair list. Their sums, `Σ_T T/|T|³` and
//! `Σ_T |T|⁻³`, converge only conditionally in three dimensions and slowly in two, so what is
//! missing beyond the list does not go to zero with the cutoff. Through 0.2.3 it was missing: the
//! energy of a crystal depended on which periodic image of each atom was listed, by
//! `(4π/3V) M_q · M_μ` — 0.03 eV for one water molecule in a 6 Å cube, at any cutoff — and
//! symmetry-equivalent atoms of a charged cell felt different forces.
//!
//! # The term
//!
//! The potential of the images beyond the list, `S(r) = Σ_{T ∉ list} 1/|r + T|`, is defined by the
//! same Ewald limit as the charges use. At the separation `d = r_b − r_a` of a pair, a charge at `a`
//! has `q_a μ_b·∇S(d)` with a dipole at `b`, and two dipoles have `−μ_a·∇∇S(d)·μ_b`; the quadrupole
//! that NDDO gives to a p shell of density `P`, `Q²` in each direction, has `−q_a Q_b² P_b:∇∇S(d)`
//! with a charge:
//!
//! ```text
//! E = Σ_ab { q_a μ_b·∇S − ½ μ_a·∇∇S·μ_b − q_a Q_b² P_b:∇∇S }(d_ab)
//! ```
//!
//! `S` is taken from the lattice sum itself, so the list and what lies beyond it add up to the whole
//! crystal, whichever images the list holds. Expanding `S` about `d = 0` would be cheaper, and good
//! while the separations are small beside the cutoff; but in a long cell the energy then steps by up
//! to a meV where an atom moves past the point at which another of its images is nearer.
//!
//! NDDO's multipoles are not points. What their extent and softness change for the images beyond the
//! list falls off faster by two powers, and is added as a slope `S_ab` and constants `X_ab`, `W_ab`
//! per pair of elements: `q_a μ_b·S_ab·d`, `½ μ_a·X_ab·μ_b`, `−q_a P_b:W_ab`. See
//! [`crate::pbc::tail::MultipoleTail`].
//!
//! `E` is quadratic in the density, so everything downstream follows from its two potentials
//! `∂E/∂q` and `∂E/∂μ`; see [`SurfaceTerm::potentials`].

use crate::basis::Basis;
use crate::constants::AM1_EV;
use crate::error::Result;
use crate::lattice::{ImageOffset, Lattice};
use crate::linalg::Matrix;
use crate::math::{Mat3, Vec3};
use crate::params::Am1Parameters;
use crate::pbc::ewald::{phased_delta, q_folds_to_gamma, LongRangeKernel};
use crate::pbc::tail::{DipolePair, MultipoleTail, Quadrupole, SoftDipole};
use crate::system::Molecule;

type Tensor = [[f64; 3]; 3];

/// Charge and hybrid dipole (e, e·Bohr) of every atom.
#[derive(Clone, Debug)]
pub(crate) struct Moments {
    pub charge: Vec<f64>,
    pub dipole: Vec<Vec3>,
    /// The density of the p shell, symmetrized.
    pub shell: Vec<Tensor>,
}

/// `∂E/∂q_a` (eV/e), `∂E/∂μ_a` (eV per e·Bohr) and `∂E/∂P_a` (eV) of every atom.
#[derive(Clone, Debug)]
pub(crate) struct Potentials {
    pub charge: Vec<f64>,
    pub dipole: Vec<Vec3>,
    pub shell: Vec<Tensor>,
}

/// See the module documentation.
#[derive(Clone, Debug)]
pub(crate) struct SurfaceTerm {
    /// `∇S` and `∇∇S` (eV) at `r_b − r_a`, row `a`, column `b`.
    beyond: Vec<Field>,
    kernel: LongRangeKernel,
    position: Vec<Vec3>,
    core_charge: Vec<f64>,
    /// `−2 dd`: hybrid dipole per unit of s–p density.
    hybrid: Vec<f64>,
    /// `Q²` of the p shell, where multipoles beyond the dipole are included.
    quadrupole: Vec<f64>,
    ao: Vec<(usize, usize)>,
    lattice: Lattice,
    translations: Vec<ImageOffset>,
    soft: Option<Soft>,
}

/// A field and its gradient.
type Field = (Vec3, Tensor);

/// The extent of the dipoles, as seen by the charges beyond the pair list.
#[derive(Clone, Debug)]
struct Soft {
    cutoff: f64,
    /// Which element, by order of appearance, each atom is.
    species: Vec<usize>,
    /// For a dipole of the first element and a charge of the second; `None` without a dipole.
    kinds: Vec<Vec<Option<Kind>>>,
    tables: Vec<Vec<Tables>>,
}

/// How the multipoles of one element meet a charge and, where it has one, a dipole of another.
#[derive(Clone, Copy, Debug)]
struct Kind {
    dipole: SoftDipole,
    quadrupole: Quadrupole,
    pair: Option<DipolePair>,
}

/// `S`, `W` and `X` of the module documentation.
#[derive(Clone, Copy, Debug, Default)]
struct Tables {
    slope: Tensor,
    quadrupole: Tensor,
    pair: Tensor,
}

impl Tables {
    fn of(tail: &MultipoleTail, kind: &Kind) -> Self {
        Self {
            slope: tail.slope(kind.dipole),
            quadrupole: tail.even(&kind.quadrupole),
            pair: kind.pair.map_or([[0.0; 3]; 3], |p| tail.even(&p)),
        }
    }
}

fn contract(h: &Tensor, k: &Tensor) -> f64 {
    h.iter()
        .flatten()
        .zip(k.iter().flatten())
        .map(|(h, k)| h * k)
        .sum()
}

fn add_scaled(to: &mut Tensor, h: &Tensor, x: f64) {
    for (row, add) in to.iter_mut().zip(h) {
        for (v, h) in row.iter_mut().zip(add) {
            *v += x * h;
        }
    }
}

fn outer(a: Vec3, b: Vec3) -> Tensor {
    a.to_array().map(|x| b.to_array().map(|y| x * y))
}

impl Soft {
    fn new(
        molecule: &Molecule,
        params: &Am1Parameters,
        lattice: &Lattice,
        listed: &[ImageOffset],
        cutoff: f64,
    ) -> Result<Self> {
        let mut elements: Vec<u8> = Vec::new();
        let mut species = Vec::new();
        for atom in &molecule.atoms {
            let known = elements.iter().position(|z| *z == atom.z);
            species.push(known.unwrap_or(elements.len()));
            if known.is_none() {
                elements.push(atom.z);
            }
        }
        let elements = elements
            .iter()
            .map(|z| params.element(*z))
            .collect::<Result<Vec<_>>>()?;
        let kinds = elements
            .iter()
            .map(|of| {
                let kind = |by: &&crate::params::Am1Element| {
                    (of.has_p() && of.dd > 0.0).then(|| Kind {
                        dipole: SoftDipole {
                            arm: of.dd,
                            eta: of.rho1 + by.rho0,
                        },
                        quadrupole: Quadrupole {
                            arm: of.qq,
                            eta: of.rho2 + by.rho0,
                        },
                        pair: (by.has_p() && by.dd > 0.0).then_some(DipolePair {
                            arms: [of.dd, by.dd],
                            eta: of.rho1 + by.rho1,
                        }),
                    })
                };
                elements.iter().map(kind).collect()
            })
            .collect();
        let mut out = Self {
            cutoff,
            species,
            kinds,
            tables: Vec::new(),
        };
        out.tables = out.tables_in(lattice, listed);
        Ok(out)
    }

    fn tables_in(&self, lattice: &Lattice, listed: &[ImageOffset]) -> Vec<Vec<Tables>> {
        let tail = MultipoleTail::new(lattice, self.cutoff, listed);
        let one = |k: &Option<Kind>| k.map_or(Tables::default(), |k| Tables::of(&tail, &k));
        self.kinds
            .iter()
            .map(|row| row.iter().map(one).collect())
            .collect()
    }

    fn kind(&self, multipole: usize, charge: usize) -> Option<Kind> {
        self.kinds[self.species[multipole]][self.species[charge]]
    }

    fn table(&self, multipole: usize, charge: usize) -> &Tables {
        &self.tables[self.species[multipole]][self.species[charge]]
    }

    /// `S·v` for the dipole of one atom and the charge of another.
    fn field(&self, dipole: usize, charge: usize, v: Vec3) -> Vec3 {
        apply(&self.table(dipole, charge).slope, v)
    }
}

fn apply(h: &Tensor, v: Vec3) -> Vec3 {
    let x = v.to_array();
    let row = |r: &[f64; 3]| r[0] * x[0] + r[1] * x[1] + r[2] * x[2];
    Vec3::new(row(&h[0]), row(&h[1]), row(&h[2]))
}

/// `∇S(d)` and `∇∇S(d)`, eV.
fn dropped_images(
    kernel: &LongRangeKernel,
    lattice: &Lattice,
    translations: &[ImageOffset],
    d: Vec3,
) -> Field {
    let mut g = kernel.pair_potential_gradient(d);
    let mut h = kernel.pair_potential_hessian(d);
    for offset in translations {
        let v = d + lattice.translation(*offset);
        let r = v.norm();
        if r < 1.0e-10 {
            continue;
        }
        let i3 = r.powi(-3);
        g += v * i3;
        let u = (v / r).to_array();
        for (i, row) in h.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x -= (3.0 * u[i] * u[j] - f64::from(i == j)) * i3;
            }
        }
    }
    (g * AM1_EV, h.map(|row| row.map(|v| v * AM1_EV)))
}

/// The tensor less a third of its trace. In three dimensions that of `∇∇S` is a constant that
/// belongs to the neutralizing background, which the quadrupoles do not see.
fn traceless(t: &Tensor) -> Tensor {
    let mean = (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    std::array::from_fn(|i| std::array::from_fn(|j| t[i][j] - if i == j { mean } else { 0.0 }))
}

impl SurfaceTerm {
    /// `None` when no atom has a hybrid dipole, in which case the term vanishes identically.
    pub(crate) fn new(
        molecule: &Molecule,
        params: &Am1Parameters,
        basis: &Basis,
        translations: &[ImageOffset],
        kernel: &LongRangeKernel,
        tail_cutoff: Option<f64>,
    ) -> Result<Option<Self>> {
        let Some(lattice) = molecule.cell else {
            return Ok(None);
        };
        let mut core_charge = Vec::new();
        let mut hybrid = Vec::new();
        let mut quadrupole = Vec::new();
        for atom in &molecule.atoms {
            let e = params.element(atom.z)?;
            core_charge.push(e.core_charge);
            hybrid.push(if e.has_p() { -2.0 * e.dd } else { 0.0 });
            quadrupole.push(match tail_cutoff {
                Some(_) if e.has_p() && e.dd > 0.0 => e.qq * e.qq,
                _ => 0.0,
            });
        }
        if hybrid.iter().all(|h| *h == 0.0) {
            return Ok(None);
        }
        let mut out = Self {
            beyond: Vec::new(),
            kernel: kernel.clone(),
            position: molecule.atoms.iter().map(|a| a.position).collect(),
            core_charge,
            hybrid,
            quadrupole,
            ao: (0..molecule.atoms.len())
                .map(|a| (basis.atom_offset[a], basis.atom_norb[a]))
                .collect(),
            lattice,
            translations: translations.to_vec(),
            soft: tail_cutoff
                .map(|cutoff| Soft::new(molecule, params, &lattice, translations, cutoff))
                .transpose()?,
        };
        out.settle();
        Ok(Some(out))
    }

    /// Fill `beyond` for the present positions.
    fn settle(&mut self) {
        use rayon::prelude::*;
        let n = self.position.len();
        let fields: Vec<Field> = self
            .pairs()
            .par_iter()
            .map(|&(a, b)| self.field_at(self.position[b] - self.position[a]))
            .collect();
        self.beyond = vec![(Vec3::zero(), [[0.0; 3]; 3]); n * n];
        for (&(a, b), &(g, h)) in self.pairs().iter().zip(&fields) {
            self.beyond[b * n + a] = (g * -1.0, h);
            self.beyond[a * n + b] = (g, h);
        }
    }

    fn field_at(&self, d: Vec3) -> Field {
        dropped_images(&self.kernel, &self.lattice, &self.translations, d)
    }

    /// The pairs, `a ≤ b`, of which one atom has multipoles.
    fn pairs(&self) -> Vec<(usize, usize)> {
        let n = self.position.len();
        (0..n)
            .flat_map(|a| (a..n).map(move |b| (a, b)))
            .filter(|&(a, b)| self.hybrid[a] != 0.0 || self.hybrid[b] != 0.0)
            .collect()
    }

    /// What multiplies `∇S` and `∇∇S` in the energy of a pair.
    fn weights(&self, m: &Moments, a: usize, b: usize) -> (Vec3, Tensor) {
        let share = if a == b { 0.5 } else { 1.0 };
        let mut w = [[0.0; 3]; 3];
        add_scaled(&mut w, &outer(m.dipole[a], m.dipole[b]), -0.5 * share);
        add_scaled(&mut w, &outer(m.dipole[b], m.dipole[a]), -0.5 * share);
        for (q, p) in [(a, b), (b, a)] {
            let x = -share * m.charge[q] * self.quadrupole[p];
            add_scaled(&mut w, &traceless(&m.shell[p]), x);
        }
        (m.dipole[b] * m.charge[a] - m.dipole[a] * m.charge[b], w)
    }

    /// Net charges and hybrid dipoles of a density (its on-site, `T = 0` part).
    pub(crate) fn moments(&self, p0: &Matrix) -> Moments {
        let mut m = self.moments_of_change(p0);
        for (q, z) in m.charge.iter_mut().zip(&self.core_charge) {
            *q += z;
        }
        m
    }

    /// The part of [`Self::moments`] linear in the density: what a density *change* carries.
    pub(crate) fn moments_of_change(&self, dp: &Matrix) -> Moments {
        let mut charge = Vec::with_capacity(self.ao.len());
        let mut dipole = Vec::with_capacity(self.ao.len());
        for (&(off, n), w) in self.ao.iter().zip(&self.hybrid) {
            charge.push(-(0..n).map(|k| dp[(off + k, off + k)]).sum::<f64>());
            dipole.push(if n == 4 {
                // Symmetrized: a response density need not be symmetric block by block.
                let sp = |k: usize| 0.5 * (dp[(off, off + k)] + dp[(off + k, off)]);
                Vec3::new(sp(1), sp(2), sp(3)) * *w
            } else {
                Vec3::zero()
            });
        }
        let shell = self
            .ao
            .iter()
            .map(|&(off, n)| {
                let p =
                    |i: usize, j: usize| 0.5 * (dp[(off + i, off + j)] + dp[(off + j, off + i)]);
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| if n == 4 { p(i + 1, j + 1) } else { 0.0 })
                })
            })
            .collect();
        Moments {
            charge,
            dipole,
            shell,
        }
    }

    /// Every charge `a` with every atom `b` that has higher multipoles, when their extent is
    /// included; an atom meets its own images.
    fn soft_pairs(&self) -> impl Iterator<Item = (&Soft, usize, usize)> {
        let n = self.position.len();
        self.soft.iter().flat_map(move |s| {
            (0..n)
                .filter(move |b| self.hybrid[*b] != 0.0)
                .flat_map(move |b| (0..n).map(move |a| (s, a, b)))
        })
    }

    /// The potentials of a set of moments. Linear in them, so the same call serves the SCF and a
    /// response; the energy is `½ (Σ q ∂E/∂q + Σ μ·∂E/∂μ)`.
    pub(crate) fn potentials(&self, m: &Moments) -> Potentials {
        let n = self.position.len();
        let mut out = Potentials {
            charge: vec![0.0; n],
            dipole: vec![Vec3::zero(); n],
            shell: vec![[[0.0; 3]; 3]; n],
        };
        for a in 0..n {
            for b in (0..n).filter(|b| self.hybrid[*b] != 0.0) {
                let (g, h) = &self.beyond[a * n + b];
                out.charge[a] += m.dipole[b].dot(*g);
                out.dipole[b] += *g * m.charge[a];
                if self.hybrid[a] != 0.0 {
                    out.dipole[b] -= apply(h, m.dipole[a]);
                }
                if self.quadrupole[b] != 0.0 {
                    let h = traceless(h);
                    out.charge[a] -= self.quadrupole[b] * contract(&h, &m.shell[b]);
                    add_scaled(&mut out.shell[b], &h, -self.quadrupole[b] * m.charge[a]);
                }
            }
        }
        for (s, a, b) in self.soft_pairs() {
            let f = s.field(b, a, self.position[b] - self.position[a]);
            out.charge[a] += m.dipole[b].dot(f);
            out.dipole[b] += f * m.charge[a];
            let t = s.table(b, a);
            out.charge[a] -= contract(&t.quadrupole, &m.shell[b]);
            add_scaled(&mut out.shell[b], &t.quadrupole, -m.charge[a]);
            // Each pair of dipoles comes by twice, once for either of them.
            out.dipole[b] += apply(&t.pair, m.dipole[a]);
        }
        out
    }

    /// Add the potentials to the on-site block of a Fock matrix: `∂q_a/∂P_μμ = −1` and
    /// `∂μ_a/∂P_sp = −2 dd` over the two equal elements.
    pub(crate) fn add_to_fock(&self, f0: &mut Matrix, v: &Potentials) {
        for (a, &(off, n)) in self.ao.iter().enumerate() {
            for k in 0..n {
                f0[(off + k, off + k)] -= v.charge[a];
            }
            if n == 4 {
                let field = v.dipole[a].to_array();
                for k in 0..3 {
                    let x = 0.5 * self.hybrid[a] * field[k];
                    f0[(off, off + 1 + k)] += x;
                    f0[(off + 1 + k, off)] += x;
                    for l in 0..3 {
                        f0[(off + 1 + k, off + 1 + l)] += v.shell[a][k][l];
                    }
                }
            }
        }
    }

    /// What `½ Tr[P (H + F)]` misses of this term's energy, once [`Self::add_to_fock`] has put it
    /// into `F`: `½ Σ_a Z_a ∂E/∂q_a`, the same form as for the monopole correction.
    pub(crate) fn energy_offset(&self, v: &Potentials) -> f64 {
        0.5 * self
            .core_charge
            .iter()
            .zip(&v.charge)
            .map(|(z, v)| z * v)
            .sum::<f64>()
    }

    /// The energy itself, eV per cell.
    #[cfg(test)]
    pub(crate) fn energy(&self, m: &Moments) -> f64 {
        let v = self.potentials(m);
        let mut e = 0.0;
        for a in 0..self.position.len() {
            let shell = contract(&m.shell[a], &v.shell[a]);
            e += 0.5 * (m.charge[a] * v.charge[a] + m.dipole[a].dot(v.dipole[a]) + shell);
        }
        e
    }

    /// `∂E/∂r_a` at fixed moments, eV/Bohr.
    pub(crate) fn gradient(&self, m: &Moments) -> Vec<Vec3> {
        use rayon::prelude::*;
        let n = self.position.len();
        let mut g = vec![Vec3::zero(); n];
        let pairs = self.pairs();
        let by_pair: Vec<Vec3> = pairs
            .par_iter()
            .map(|&(a, b)| {
                if a == b {
                    return Vec3::zero();
                }
                let d = self.position[b] - self.position[a];
                let (w, tensor) = self.weights(m, a, b);
                let mut f = apply(&self.beyond[a * n + b].1, w).to_array();
                for (axis, f) in f.iter_mut().enumerate() {
                    let e = unit(axis) * STEP;
                    let (up, down) = (self.field_at(d + e).1, self.field_at(d - e).1);
                    *f += (contract(&up, &tensor) - contract(&down, &tensor)) / (2.0 * STEP);
                }
                Vec3::new(f[0], f[1], f[2])
            })
            .collect();
        for (&(a, b), f) in pairs.iter().zip(&by_pair) {
            g[b] += *f;
            g[a] -= *f;
        }
        for (s, a, b) in self.soft_pairs() {
            let f = s.field(b, a, m.dipole[b]) * m.charge[a];
            g[b] += f;
            g[a] -= f;
        }
        g
    }

    /// `∂E/∂ε` for a homogeneous strain at fixed moments and a fixed set of images, projected on
    /// the periodic directions, eV.
    ///
    /// The lattice sums have to be taken anew for a strained lattice, by central differences: they
    /// are evaluated to rounding.
    pub(crate) fn strain(&self, m: &Moments) -> Result<Tensor> {
        use rayon::prelude::*;
        let n = self.position.len();
        let p = self.lattice.periodic_projector();
        let mut out = [[0.0; 3]; 3];
        let pairs: Vec<(Vec3, Vec3, Tensor)> = self
            .pairs()
            .into_iter()
            .map(|(a, b)| {
                let (w, tensor) = self.weights(m, a, b);
                (self.position[b] - self.position[a], w, tensor)
            })
            .collect();
        // Turning the crystal turns the fields with it. The moments stay, and without this part the
        // stress is not symmetric.
        let mut turning = [[0.0; 3]; 3];
        for (&(a, b), (_, w, tensor)) in self.pairs().iter().zip(&pairs) {
            let (g, h) = &self.beyond[a * n + b];
            add_scaled(&mut turning, &outer(*w, *g), 1.0);
            add_scaled(&mut turning, &product(tensor, h), 2.0);
        }
        let turning = product(&p, &product(&turning, &p));
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] += 0.5 * (turning[i][j] - turning[j][i]);
            }
        }
        // The same for the extent of the multipoles, element by element. What multiplies each table:
        let kinds = self.soft.as_ref().map_or(0, |s| s.kinds.len());
        let mut soft = vec![vec![Tables::default(); kinds]; kinds];
        for (s, a, b) in self.soft_pairs() {
            let d = self.position[b] - self.position[a];
            let k = &mut soft[s.species[b]][s.species[a]];
            add_scaled(&mut k.slope, &outer(m.dipole[b], d), m.charge[a]);
            add_scaled(&mut k.quadrupole, &m.shell[b], -m.charge[a]);
            add_scaled(&mut k.pair, &outer(m.dipole[b], m.dipole[a]), 0.5);
        }
        let soft_pairs = || (0..kinds).flat_map(|x| (0..kinds).map(move |y| (x, y)));
        if let Some(s) = &self.soft {
            for (x, y) in soft_pairs() {
                let (slope, k) = (&s.tables[x][y].slope, &soft[x][y].slope);
                for (alpha, row) in out.iter_mut().enumerate() {
                    for (beta, v) in row.iter_mut().enumerate() {
                        *v += (0..3).map(|i| k[i][beta] * slope[i][alpha]).sum::<f64>();
                    }
                }
            }
        }
        // A rotation of the lattice alone, which turns every tensor with it. The energy of the whole
        // crystal does not change in a rotation of everything, so without this part the stress is
        // not symmetric.
        let mut rotated = |t: &Tensor, k: &Tensor| {
            for (alpha, row) in out.iter_mut().enumerate() {
                for (beta, v) in row.iter_mut().enumerate() {
                    let m = |a: usize, b: usize| -> f64 {
                        (0..3).map(|j| (k[a][j] + k[j][a]) * t[j][b]).sum()
                    };
                    *v += 0.5 * (m(alpha, beta) - m(beta, alpha));
                }
            }
        };
        if let Some(s) = &self.soft {
            for (x, y) in soft_pairs() {
                let (t, k) = (&s.tables[x][y], &soft[x][y]);
                rotated(&t.slope, &k.slope);
                rotated(&t.quadrupole, &k.quadrupole);
                rotated(&t.pair, &k.pair);
            }
        }
        // The lattice stretches.
        for alpha in 0..3 {
            for beta in alpha..3 {
                let e = stretch(&p, alpha, beta);
                if e.iter().flatten().all(|v| v.abs() < 1.0e-14) {
                    continue;
                }
                let energy_at = |x: f64| -> Result<f64> {
                    let col = self.lattice.cell.col.map(|c| c + apply(&e, c) * x);
                    let lattice = Lattice::new(
                        Mat3::from_columns(col[0], col[1], col[2]),
                        self.lattice.periodic,
                    )?;
                    let Some(kernel) = LongRangeKernel::for_lattice(&lattice)? else {
                        return Ok(0.0);
                    };
                    let by_pair: Vec<f64> = pairs
                        .par_iter()
                        .map(|(d, w, tensor)| {
                            let d = *d + apply(&e, *d) * x;
                            let (g, h) = dropped_images(&kernel, &lattice, &self.translations, d);
                            w.dot(g) + contract(&h, tensor)
                        })
                        .collect();
                    let mut energy: f64 = by_pair.iter().sum();
                    if let Some(s) = &self.soft {
                        let at = s.tables_in(&lattice, &self.translations);
                        for (x, y) in soft_pairs() {
                            let (t, k) = (&at[x][y], &soft[x][y]);
                            energy += contract(&t.slope, &k.slope)
                                + contract(&t.quadrupole, &k.quadrupole)
                                + contract(&t.pair, &k.pair);
                        }
                    }
                    Ok(energy)
                };
                let d = (energy_at(STRAIN)? - energy_at(-STRAIN)?) / (2.0 * STRAIN);
                out[alpha][beta] += d;
                if alpha != beta {
                    out[beta][alpha] += d;
                }
            }
        }
        Ok(out)
    }
}

/// Step of the central differences of an analytic second derivative, Bohr. The images left out are
/// at least some fifteen Bohr away, so the error is `(h/R)²` of a small term.
const STEP: f64 = 0.01;

/// The same for a strain.
const STRAIN: f64 = 2.0e-4;

fn unit(axis: usize) -> Vec3 {
    let mut e = [0.0; 3];
    e[axis] = 1.0;
    Vec3::new(e[0], e[1], e[2])
}

fn product(a: &Tensor, b: &Tensor) -> Tensor {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// The symmetric strain along `alpha`, `beta` within the periodic directions.
fn stretch(p: &Tensor, alpha: usize, beta: usize) -> Tensor {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| 0.5 * (p[i][alpha] * p[beta][j] + p[i][beta] * p[alpha][j]))
    })
}

type C = [f64; 2];
type CTensor = [[C; 3]; 3];

/// The dipole term of a perturbation that repeats with a phase, `X_b(T) = X_b e^{iq·T}`.
///
/// The potential of the images beyond the list, `S(q; d) = Σ_{T ∉ list} e^{iq·T}/|d + T|`,
/// carries the phases too. The displacement terms need its third and fourth derivatives, from
/// central differences of the analytic second one.
pub(crate) struct PhasedSurface {
    term: SurfaceTerm,
    moments: Moments,
    /// `∇S(q; d_ab)`, `∇∇S(q; d_ab)` and the same at `q = 0`; row `a`, column `b`.
    gradient: Vec<[C; 3]>,
    hessian: Vec<CTensor>,
    hessian_0: Vec<Tensor>,
    /// What the extent of the dipoles adds to a charge at `a` with a dipole at `b`, and to a dipole
    /// at `a` with a charge at `b`; the same at `q = 0`.
    soft: Vec<[SoftTable; 2]>,
    soft_0: Vec<[SoftTable; 2]>,
    /// `∇∇∇S`, stored as the derivative of the second-derivative tensor along each axis.
    third: Vec<[CTensor; 3]>,
    third_0: Vec<[Tensor; 3]>,
    /// Fixed-density second derivative of each pair's energy, `q` and `q = 0`.
    pair: Vec<CTensor>,
    pair_0: Vec<Tensor>,
}

/// A field and its Jacobian, `[k][l] = ∂F_k/∂d_l`.
#[derive(Clone, Copy, Default)]
struct SoftTable {
    value: [C; 3],
    slope: CTensor,
    quadrupole: CTensor,
    /// Two dipoles; the same in both tables of a pair.
    pair: CTensor,
}

impl SoftTable {
    const ZERO: Self = Self {
        value: [[0.0; 2]; 3],
        slope: [[[0.0; 2]; 3]; 3],
        quadrupole: [[[0.0; 2]; 3]; 3],
        pair: [[[0.0; 2]; 3]; 3],
    };
}

#[derive(Clone)]
struct PairTables {
    soft: [SoftTable; 2],
    gradient: [C; 3],
    hessian: CTensor,
    third: [CTensor; 3],
    pair: CTensor,
}

impl PairTables {
    const ZERO: Self = Self {
        soft: [SoftTable::ZERO; 2],
        gradient: [[0.0; 2]; 3],
        hessian: [[[0.0; 2]; 3]; 3],
        third: [[[[0.0; 2]; 3]; 3]; 3],
        pair: [[[0.0; 2]; 3]; 3],
    };

    /// `S(q; −d) = S(q; d)*`, so the pair taken the other way round follows from this one.
    fn reversed(&self) -> Self {
        let odd = |v: C| [-v[0], v[1]];
        let even = |v: C| [v[0], -v[1]];
        let turn = |t: &SoftTable| SoftTable {
            value: t.value.map(odd),
            slope: t.slope.map(|r| r.map(even)),
            quadrupole: t.quadrupole.map(|r| r.map(even)),
            pair: t.pair.map(|r| r.map(even)),
        };
        Self {
            // The charge and the dipole change places.
            soft: [turn(&self.soft[1]), turn(&self.soft[0])],
            gradient: self.gradient.map(odd),
            hessian: self.hessian.map(|r| r.map(even)),
            third: self.third.map(|t| t.map(|r| r.map(odd))),
            pair: self.pair.map(|r| r.map(even)),
        }
    }
}

impl PhasedSurface {
    pub(crate) fn new(term: SurfaceTerm, p0: &Matrix, q_cart: Vec3) -> Result<Self> {
        use rayon::prelude::*;
        let kernel = &term.kernel;
        let nat = term.position.len();
        let moments = term.moments(p0);
        let at_gamma = q_folds_to_gamma(&term.lattice, q_cart);
        let multipole_tail = term.soft.as_ref().map(|s| {
            (
                s,
                MultipoleTail::new(&term.lattice, s.cutoff, &term.translations),
            )
        });
        // The extent of the dipoles at `q = 0`, where it is a slope.
        let soft_at_gamma = |a: usize, b: usize| -> [SoftTable; 2] {
            let mut out = [SoftTable::default(); 2];
            let Some(s) = term.soft.as_ref() else {
                return out;
            };
            let d = term.position[b] - term.position[a];
            for (t, (dipole, charge)) in out.iter_mut().zip([(b, a), (a, b)]) {
                if term.hybrid[dipole] == 0.0 {
                    continue;
                }
                let v = s.field(dipole, charge, d).to_array();
                let table = s.table(dipole, charge);
                let complex = |h: &Tensor| h.map(|row| row.map(|x| [x, 0.0]));
                t.value = v.map(|x| [x, 0.0]);
                t.quadrupole = complex(&table.quadrupole);
                t.pair = complex(&table.pair);
                // An atom and its own images move together.
                if a != b {
                    t.slope = complex(&table.slope);
                }
            }
            out
        };
        let pairs: Vec<(usize, usize)> = (0..nat)
            .flat_map(|a| (a..nat).map(move |b| (a, b)))
            .collect();
        let tables = |q: Vec3, a: usize, b: usize| -> Result<PairTables> {
            if term.hybrid[a] == 0.0 && term.hybrid[b] == 0.0 {
                return Ok(PairTables::ZERO);
            }
            let d = term.position[b] - term.position[a];
            let s = |x: Vec3| phased_delta(q, x, &term.lattice, &term.translations, kernel, a == b);
            let here = s(d);
            let mut third = [[[[0.0; 2]; 3]; 3]; 3];
            for (axis, t) in third.iter_mut().enumerate() {
                let e = unit(axis) * STEP;
                *t = combine(&[
                    (0.5 / STEP, &s(d + e).hessian),
                    (-0.5 / STEP, &s(d - e).hessian),
                ]);
            }
            // The pair's energy is `w·∇S + W:∇∇S`.
            let (qa, qb) = (moments.charge[a], moments.charge[b]);
            let (ma, mb) = (moments.dipole[a], moments.dipole[b]);
            let (w, tensor) = term.weights(&moments, a, b);
            let w = w.to_array();
            let mut pair = combine(&[(w[0], &third[0]), (w[1], &third[1]), (w[2], &third[2])]);
            if a != b && tensor.iter().flatten().any(|x| x.abs() > 1.0e-12) {
                let axes = Matrix::from_row_major(3, 3, tensor.concat());
                let (values, vectors) = crate::linalg::symmetric_eigen(&axes)?;
                for (k, x) in values.iter().enumerate() {
                    let e = Vec3::new(vectors[(0, k)], vectors[(1, k)], vectors[(2, k)]) * STEP;
                    let x = x / (STEP * STEP);
                    let bend = combine(&[
                        (x, &s(d + e).hessian),
                        (x, &s(d - e).hessian),
                        (-2.0 * x, &here.hessian),
                    ]);
                    pair = combine(&[(1.0, &pair), (1.0, &bend)]);
                }
            }
            let mut soft = [SoftTable::default(); 2];
            if q_folds_to_gamma(&term.lattice, q) {
                soft = soft_at_gamma(a, b);
            } else if let Some((s, tail)) = &multipole_tail {
                let sides = [(b, a, mb * qa), (a, b, ma * -qb)];
                for (t, (dipole, charge, w)) in soft.iter_mut().zip(sides) {
                    if let Some(kind) = s.kind(dipole, charge) {
                        let f = tail.phased(kind.dipole, q, d, w);
                        (t.value, t.slope) = (f.value, f.jacobian);
                        t.quadrupole = tail.even_phased(&kind.quadrupole, q, d);
                        if let Some(p) = kind.pair {
                            t.pair = tail.even_phased(&p, q, d);
                        }
                        pair = combine(&[(1.0, &pair), (1.0, &f.second)]);
                    }
                }
            }
            // The quadrupoles, as points and as they are.
            for (t, p) in soft.iter_mut().zip([b, a]) {
                let mean = (0..3).map(|i| here.hessian[i][i][0]).sum::<f64>() / 3.0;
                for i in 0..3 {
                    for j in 0..3 {
                        let h = here.hessian[i][j];
                        let q2 = term.quadrupole[p];
                        t.quadrupole[i][j][0] += q2 * (h[0] - if i == j { mean } else { 0.0 });
                        t.quadrupole[i][j][1] += q2 * h[1];
                    }
                }
            }
            Ok(PairTables {
                soft,
                gradient: here.gradient,
                hessian: here.hessian,
                third,
                pair,
            })
        };
        let built: Vec<(PairTables, PairTables)> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let still = tables(Vec3::zero(), a, b)?;
                Ok(match at_gamma {
                    true => (still.clone(), still),
                    false => (tables(q_cart, a, b)?, still),
                })
            })
            .collect::<Result<_>>()?;

        let n = nat * nat;
        let mut out = Self {
            gradient: vec![[[0.0; 2]; 3]; n],
            soft: vec![[SoftTable::default(); 2]; n],
            soft_0: vec![[SoftTable::default(); 2]; n],
            hessian: vec![[[[0.0; 2]; 3]; 3]; n],
            hessian_0: vec![[[0.0; 3]; 3]; n],
            third: vec![[[[[0.0; 2]; 3]; 3]; 3]; n],
            third_0: vec![[[[0.0; 3]; 3]; 3]; n],
            pair: vec![[[[0.0; 2]; 3]; 3]; n],
            pair_0: vec![[[0.0; 3]; 3]; n],
            term,
            moments,
        };
        let real = |t: &CTensor| t.map(|r| r.map(|v| v[0]));
        let mut store = |i: usize, t: &PairTables, t0: &PairTables| {
            out.gradient[i] = t.gradient;
            out.soft[i] = t.soft;
            out.soft_0[i] = t0.soft;
            out.hessian[i] = t.hessian;
            out.hessian_0[i] = real(&t0.hessian);
            out.third[i] = t.third;
            out.third_0[i] = t0.third.map(|t| real(&t));
            out.pair[i] = t.pair;
            out.pair_0[i] = real(&t0.pair);
        };
        for (&(a, b), (t, t0)) in pairs.iter().zip(&built) {
            store(a * nat + b, t, t0);
            if a != b {
                store(b * nat + a, &t.reversed(), &t0.reversed());
            }
        }
        Ok(out)
    }

    fn nat(&self) -> usize {
        self.term.position.len()
    }

    /// The same for a displacement that repeats in every cell without a phase.
    pub(crate) fn at_rest(term: &SurfaceTerm, p0: &Matrix) -> Result<Self> {
        Self::new(term.clone(), p0, Vec3::zero())
    }

    /// Add the fixed-density second derivative through `add(row, column, value)`.
    pub(crate) fn add_skeleton(&self, mut add: impl FnMut(usize, usize, C)) {
        let nat = self.nat();
        for a in 0..nat {
            for b in 0..nat {
                let i = a * nat + b;
                for x in 0..3 {
                    for y in 0..3 {
                        let v = self.pair[i][x][y];
                        add(3 * a + x, 3 * a + y, [self.pair_0[i][x][y], 0.0]);
                        add(3 * a + x, 3 * b + y, [-v[0], -v[1]]);
                    }
                }
            }
        }
    }

    /// Fock change from displacing atom `c` along `axis` in every cell, with the phase, at fixed
    /// density.
    pub(crate) fn fock_of_displacement(&self, c: usize, axis: usize) -> (Matrix, Matrix) {
        let nat = self.nat();
        let mut charge = vec![[0.0; 2]; nat];
        let mut dipole = vec![[[0.0; 2]; 3]; nat];
        let mut shell = vec![[[[0.0; 2]; 3]; 3]; nat];
        let square = &self.term.quadrupole;
        let (qc, mc) = (self.moments.charge[c], self.moments.dipole[c].to_array());
        for a in 0..nat {
            let i = a * nat + c;
            let [cd, dc] = &self.soft[i];
            for part in 0..2 {
                for k in 0..3 {
                    let h = self.hessian[i][k][axis][part];
                    charge[a][part] += mc[k] * (h + cd.slope[k][axis][part]);
                    dipole[a][k][part] -= qc * (h + dc.slope[k][axis][part])
                        + (0..3)
                            .map(|l| self.third[i][axis][k][l][part] * mc[l])
                            .sum::<f64>();
                    for l in 0..3 {
                        let t = self.third[i][axis][k][l][part];
                        charge[a][part] -= square[c] * self.moments.shell[c][k][l] * t;
                        shell[a][k][l][part] -= square[a] * qc * t;
                    }
                }
            }
        }
        // The displaced atom against everything that stays: unphased.
        for b in 0..nat {
            let i = c * nat + b;
            let (qb, mb) = (self.moments.charge[b], self.moments.dipole[b].to_array());
            let [cd, dc] = &self.soft_0[i];
            for k in 0..3 {
                let h = self.hessian_0[i][k][axis];
                charge[c][0] -= mb[k] * (h + cd.slope[k][axis][0]);
                dipole[c][k][0] += qb * (h + dc.slope[k][axis][0])
                    + (0..3)
                        .map(|l| self.third_0[i][axis][k][l] * mb[l])
                        .sum::<f64>();
                for l in 0..3 {
                    let t = self.third_0[i][axis][k][l];
                    charge[c][0] += square[b] * self.moments.shell[b][k][l] * t;
                    shell[c][k][l][0] += square[c] * qb * t;
                }
            }
        }
        self.fock(&charge, &dipole, &shell)
    }

    /// Fock change from a response of the on-site density, real and imaginary parts.
    pub(crate) fn fock_of_response(&self, dp_re: &Matrix, dp_im: &Matrix) -> (Matrix, Matrix) {
        let nat = self.nat();
        let parts = [
            self.term.moments_of_change(dp_re),
            self.term.moments_of_change(dp_im),
        ];
        let mut charge = vec![[0.0; 2]; nat];
        let mut dipole = vec![[[0.0; 2]; 3]; nat];
        let mut shell = vec![[[[0.0; 2]; 3]; 3]; nat];
        let times = |x: C, y: C| [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]];
        for a in 0..nat {
            for b in 0..nat {
                let i = a * nat + b;
                let dq = [parts[0].charge[b], parts[1].charge[b]];
                let (mr, mi) = (parts[0].dipole[b].to_array(), parts[1].dipole[b].to_array());
                for k in 0..3 {
                    let [cd, dc] = &self.soft[i];
                    let plus = |x: C, y: C| [x[0] + y[0], x[1] + y[1]];
                    let g = self.gradient[i][k];
                    let v = times(plus(g, cd.value[k]), [mr[k], mi[k]]);
                    charge[a][0] += v[0];
                    charge[a][1] += v[1];
                    let mut f = times(plus(g, dc.value[k]), dq);
                    for l in 0..3 {
                        // `−∇∇S + X` between two dipoles.
                        let x = dc.pair[k][l];
                        let h = self.hessian[i][k][l];
                        let h = times([h[0] - x[0], h[1] - x[1]], [mr[l], mi[l]]);
                        f = plus(f, h);
                        let dp = [parts[0].shell[b][k][l], parts[1].shell[b][k][l]];
                        let v = times(cd.quadrupole[k][l], dp);
                        charge[a] = [charge[a][0] - v[0], charge[a][1] - v[1]];
                        let v = times(dc.quadrupole[k][l], dq);
                        let s = &mut shell[a][k][l];
                        *s = [s[0] - v[0], s[1] - v[1]];
                    }
                    dipole[a][k][0] -= f[0];
                    dipole[a][k][1] -= f[1];
                }
            }
        }
        self.fock(&charge, &dipole, &shell)
    }

    fn fock(&self, charge: &[C], dipole: &[[C; 3]], shell: &[CTensor]) -> (Matrix, Matrix) {
        let nao = self.term.ao.iter().map(|(o, n)| o + n).max().unwrap_or(0);
        let part = |i: usize| {
            let v = Potentials {
                charge: charge.iter().map(|c| c[i]).collect(),
                dipole: dipole
                    .iter()
                    .map(|d| Vec3::new(d[0][i], d[1][i], d[2][i]))
                    .collect(),
                shell: shell.iter().map(|t| t.map(|r| r.map(|c| c[i]))).collect(),
            };
            let mut f = Matrix::zeros(nao, nao);
            self.term.add_to_fock(&mut f, &v);
            f
        };
        (part(0), part(1))
    }
}

fn combine(terms: &[(f64, &CTensor)]) -> CTensor {
    let mut out = [[[0.0; 2]; 3]; 3];
    for (w, t) in terms {
        for i in 0..3 {
            for j in 0..3 {
                for c in 0..2 {
                    out[i][j][c] += w * t[i][j][c];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Atom;

    fn lattice(dims: usize) -> Lattice {
        // Deliberately oblique.
        Lattice::from_vectors(
            Vec3::new(9.0, 0.4, 0.3),
            Vec3::new(1.5, 10.0, -0.5),
            if dims == 2 {
                Vec3::new(9.0, 0.4, 0.3).cross(Vec3::new(1.5, 10.0, -0.5))
            } else {
                Vec3::new(0.7, -1.1, 11.0)
            },
            [true, dims > 1, dims > 2],
        )
        .unwrap()
    }

    fn crystal(dims: usize) -> Molecule {
        let atoms = [
            (8u8, [0.0, 0.0, 0.0]),
            (1, [1.8, 0.2, 0.0]),
            (1, [-0.5, 1.7, 0.3]),
            (9, [4.0, 3.0, 2.5]),
            (6, [5.2, 5.0, 1.0]),
        ]
        .map(|(z, r)| Atom {
            z,
            position: Vec3::new(r[0], r[1], r[2]),
        });
        Molecule::new(atoms.to_vec()).with_cell(lattice(dims))
    }

    fn density(nao: usize) -> Matrix {
        let mut p = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..=i {
                let x = ((i * 31 + j * 17) as f64 * 0.7).sin() * 0.4 + f64::from(i == j);
                p[(i, j)] = x;
                p[(j, i)] = x;
            }
        }
        p
    }

    struct Case {
        term: SurfaceTerm,
        p: Matrix,
    }

    fn case(molecule: &Molecule, cutoff: f64) -> Case {
        let params = Am1Parameters::standard().unwrap();
        let basis = Basis::build(molecule, &params).unwrap();
        let cell = molecule.cell.unwrap();
        let kernel = LongRangeKernel::for_lattice(&cell).unwrap().unwrap();
        let list = cell.image_offsets(cutoff);
        let term = SurfaceTerm::new(molecule, &params, &basis, &list, &kernel, Some(cutoff))
            .unwrap()
            .unwrap();
        Case {
            term,
            p: density(basis.nao),
        }
    }

    fn largest(t: &Tensor) -> f64 {
        t.iter().flatten().fold(0.0, |m, v| m.max(v.abs()))
    }

    /// Below three dimensions the sum converges absolutely, so summing it is a check that shares
    /// nothing with the Ewald machinery.
    #[test]
    fn the_tensor_is_the_sum_over_the_images_left_out() {
        for (dims, far, tolerance) in [(1, 9000.0, 3.0e-5), (2, 1500.0, 2.0e-2)] {
            let cell = lattice(dims);
            let kernel = LongRangeKernel::for_lattice(&cell).unwrap().unwrap();
            let list = cell.image_offsets(30.0);
            let h = dropped_images(&kernel, &cell, &list, Vec3::zero()).1;
            let mut direct = [[0.0; 3]; 3];
            for o in cell.image_offsets(far) {
                let t = cell.translation(o);
                let r = t.norm();
                if list.contains(&o) {
                    continue;
                }
                let u = (t / r).to_array();
                for i in 0..3 {
                    for j in 0..3 {
                        let d = f64::from(i == j);
                        direct[i][j] += AM1_EV * (3.0 * u[i] * u[j] - d) / r.powi(3);
                    }
                }
            }
            let scale = largest(&h);
            for i in 0..3 {
                for j in 0..3 {
                    let e = (h[i][j] - direct[i][j]).abs() / scale;
                    assert!(
                        e < tolerance,
                        "{dims}D [{i}][{j}]: {h:?} against {direct:?}"
                    );
                }
            }
        }
    }

    /// In three dimensions the tensor tends to the depolarization of the sphere, `(4π/3V) 1`.
    #[test]
    fn the_bulk_tensor_is_the_field_of_a_uniformly_polarized_sphere() {
        let cell = lattice(3);
        let kernel = LongRangeKernel::for_lattice(&cell).unwrap().unwrap();
        let list = cell.image_offsets(120.0);
        let h = dropped_images(&kernel, &cell, &list, Vec3::zero()).1;
        let expected = 4.0 * std::f64::consts::PI / (3.0 * cell.volume()) * AM1_EV;
        for (i, row) in h.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let e = if i == j { expected } else { 0.0 };
                assert!(
                    (v - e).abs() < 0.01 * expected,
                    "[{i}][{j}] {v} against {e}"
                );
            }
        }
        let trace = h[0][0] + h[1][1] + h[2][2];
        assert!(
            (trace - 3.0 * expected).abs() < 1.0e-9 * expected,
            "{trace}"
        );
    }

    #[test]
    fn forces_and_fock_shifts_are_the_derivatives_of_the_energy() {
        for dims in 1..=3 {
            let molecule = crystal(dims);
            let c = case(&molecule, 25.0);
            let m = c.term.moments(&c.p);
            let g = c.term.gradient(&m);
            let step = 1.0e-3;
            for a in 0..molecule.atoms.len() {
                for axis in 0..3 {
                    let at = |x: f64| {
                        let mut t = c.term.clone();
                        let mut r = t.position[a].to_array();
                        r[axis] += x;
                        t.position[a] = Vec3::new(r[0], r[1], r[2]);
                        t.settle();
                        t.energy(&m)
                    };
                    let fd = (at(step) - at(-step)) / (2.0 * step);
                    assert!(
                        (fd - g[a].to_array()[axis]).abs() < 1.0e-9,
                        "{dims}D {a} {axis}"
                    );
                }
            }
            let v = c.term.potentials(&m);
            let mut f = Matrix::zeros(c.p.rows, c.p.cols);
            c.term.add_to_fock(&mut f, &v);
            for i in 0..c.p.rows {
                for j in 0..=i {
                    let at = |x: f64| {
                        let mut p = c.p.clone();
                        p[(i, j)] += x;
                        if i != j {
                            p[(j, i)] += x;
                        }
                        c.term.energy(&c.term.moments(&p))
                    };
                    let fd = (at(step) - at(-step)) / (2.0 * step);
                    let e = if i == j { f[(i, j)] } else { 2.0 * f[(i, j)] };
                    assert!((fd - e).abs() < 1.0e-9, "{dims}D F[{i},{j}] {fd} {e}");
                }
            }
            // `½ Tr[P F] + offset` is the energy.
            let half = 0.5 * c.p.frobenius_dot(&f) + c.term.energy_offset(&v);
            assert!((half - c.term.energy(&m)).abs() < 1.0e-10);
        }
    }

    /// The second derivatives at fixed moments, and the change of the Fock matrix with a
    /// displacement, are those of the forces and of the potentials.
    #[test]
    fn a_displacement_changes_forces_and_fock_matrix_as_it_should() {
        for dims in 1..=3 {
            let molecule = crystal(dims);
            let c = case(&molecule, 25.0);
            let m = c.term.moments(&c.p);
            let still = PhasedSurface::at_rest(&c.term, &c.p).unwrap();
            let n = 3 * molecule.atoms.len();
            let mut hessian = Matrix::zeros(n, n);
            still.add_skeleton(|i, j, v| hessian[(i, j)] += v[0]);
            let step = 1.0e-3;
            for a in 0..molecule.atoms.len() {
                for axis in 0..3 {
                    let at = |x: f64| {
                        let mut t = c.term.clone();
                        t.position[a] += unit(axis) * x;
                        t.settle();
                        let mut f = Matrix::zeros(c.p.rows, c.p.cols);
                        t.add_to_fock(&mut f, &t.potentials(&m));
                        (t.gradient(&m), f)
                    };
                    let (up, down) = (at(step), at(-step));
                    for (b, (x, y)) in up.0.iter().zip(&down.0).enumerate() {
                        let fd = (*x - *y) * (0.5 / step);
                        for (k, fd) in fd.to_array().into_iter().enumerate() {
                            let h = hessian[(3 * b + k, 3 * a + axis)];
                            assert!(
                                (fd - h).abs() < 1.0e-8,
                                "{dims}D {b}{k} {a}{axis}: {fd} {h}"
                            );
                        }
                    }
                    let f = still.fock_of_displacement(a, axis).0;
                    let pairs = up.1.as_slice().iter().zip(down.1.as_slice());
                    for ((x, y), f) in pairs.zip(f.as_slice()) {
                        let fd = (x - y) / (2.0 * step);
                        assert!((fd - f).abs() < 1.0e-8, "{dims}D {a}{axis}: {fd} {f}");
                    }
                }
            }
        }
    }

    /// Point multipoles in the list and beyond it together are the whole crystal: neither the
    /// length of the list nor the image an atom is listed in makes a difference.
    #[test]
    fn list_and_remainder_add_up_to_the_same_field() {
        for dims in 1..=3 {
            let cell = lattice(dims);
            let kernel = LongRangeKernel::for_lattice(&cell).unwrap().unwrap();
            let whole = |cutoff: f64, d: Vec3| {
                let list = cell.image_offsets(cutoff);
                let (mut g, _) = dropped_images(&kernel, &cell, &list, d);
                for o in &list {
                    let v = d + cell.translation(*o);
                    g -= v * (AM1_EV * v.norm().powi(-3));
                }
                g
            };
            let d = Vec3::new(3.1, 1.2, -0.7);
            let g = whole(20.0, d);
            let shifted = d + cell.cell.col[0] * 2.0;
            for other in [whole(45.0, d), whole(20.0, shifted)] {
                assert!((other - g).norm() < 1.0e-10, "{dims}D: {other:?} {g:?}");
            }
        }
    }

    #[test]
    fn the_strain_derivative_matches_a_strained_crystal() {
        for dims in 1..=3 {
            let molecule = crystal(dims);
            let c = case(&molecule, 25.0);
            let m = c.term.moments(&c.p);
            let s = c.term.strain(&m).unwrap();
            let cell = molecule.cell.unwrap();
            let p = cell.periodic_projector();
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut e = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            e[i][j] = 0.5 * (p[i][alpha] * p[beta][j] + p[i][beta] * p[alpha][j]);
                        }
                    }
                    let at = |x: f64| {
                        let f = |v: Vec3| v + apply(&e, v) * x;
                        let col = cell.cell.col.map(f);
                        let cell =
                            Lattice::new(Mat3::from_columns(col[0], col[1], col[2]), cell.periodic)
                                .unwrap();
                        let mut t = c.term.clone();
                        t.position.iter_mut().for_each(|r| *r = f(*r));
                        t.kernel = LongRangeKernel::for_lattice(&cell).unwrap().unwrap();
                        t.lattice = cell;
                        t.settle();
                        let soft = t.soft.as_mut().unwrap();
                        soft.tables = soft.tables_in(&cell, &t.translations);
                        t.energy(&m)
                    };
                    let fd = (at(1.0e-4) - at(-1.0e-4)) / 2.0e-4;
                    let mut analytic = 0.0;
                    for i in 0..3 {
                        for j in 0..3 {
                            analytic += s[i][j] * e[i][j];
                        }
                    }
                    assert!(
                        (fd - analytic).abs() < 1.0e-6,
                        "{dims}D [{alpha}][{beta}]: {analytic} against {fd}"
                    );
                }
            }
        }
    }

    /// The phased tables have to reach the static ones as `q → 0`, along a direction in which the
    /// dropped sum is continuous.
    #[test]
    fn a_long_wavelength_reaches_the_static_term_below_three_dimensions() {
        for dims in 1..=2 {
            let c = case(&crystal(dims), 40.0);
            let at =
                |q: f64| PhasedSurface::new(c.term.clone(), &c.p, Vec3::new(q, 0.0, 0.0)).unwrap();
            let (still, near) = (at(0.0), at(1.0e-7));
            let mut worst = 0.0_f64;
            let mut scale = 0.0_f64;
            let dipolar = still
                .hessian
                .iter()
                .zip(&near.hessian)
                .enumerate()
                .filter(|(i, _)| {
                    let nat = c.term.position.len();
                    c.term.hybrid[i / nat] != 0.0 || c.term.hybrid[i % nat] != 0.0
                });
            for (_, (x, y)) in dipolar {
                for i in 0..3 {
                    for j in 0..3 {
                        scale = scale.max(x[i][j][0].abs());
                        worst = worst.max((x[i][j][0] - y[i][j][0]).abs());
                    }
                }
            }
            assert!(worst < 0.1 * scale, "{dims}D: {worst} of {scale}");
        }
    }
}
