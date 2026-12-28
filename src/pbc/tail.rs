// SPDX-License-Identifier: GPL-3.0-or-later

//! What the Klopman–Ohno kernel adds to `1/R` beyond the reach of the pair list.
//!
//! NDDO's monopoles interact through `γ_η(R) = 1/√(R² + η²)`, `η = ρ⁰_a + ρ⁰_b`, not `1/R`. The Ewald
//! sum takes `1/R` over the whole lattice; the pair list takes `γ_η` as far as it reaches. This is
//! the sum of `γ_η − 1/R` over the images the pair list left out. It behaves as `−η²/2R³`, so in
//! three dimensions it is not small: `Σ_T |T|⁻³` diverges logarithmically, and neutrality does not
//! rescue it, `Σ_ab Q_a Q_b η_ab² = 2(Σ_a Q_a ρ_a)²`.
//!
//! # How it is summed
//!
//! Explicitly out to [`REACH`] times the pair list's cutoff, with the exact kernel at the exact
//! distance `|d + T|`, under a switch in that same distance. The total over pair list and tail is
//! then a function of the separation alone: it does not depend on which images the pair list
//! happened to hold, and it has the symmetry of the crystal. Through 0.2.3 the kernel was taken at
//! `|T|`. That left an error in the energy falling only as `r_c⁻²`, 10 meV for zincblende AlP, and
//! forces of 0.03 eV/Å on atoms that symmetry holds still.
//!
//! Past the switch the lattice is a continuum. In one and two dimensions that integral converges. In
//! three it is the logarithm, cut at a stated reference length: a convention, like the background of
//! a charged cell.
//!
//! # At finite `q`
//!
//! The images carry `e^{iq·T}`, the sum converges, and there is no convention to choose: what lies
//! beyond the switch averages out. The continuum term belongs to `q = 0` alone. Through 0.2.3 it was
//! added at every `q`, which moved the optical phonons of BN and AlP at the zone boundary by 50 cm⁻¹
//! from those of a supercell.

use crate::constants::AM1_EV;
use crate::error::Result;
use crate::lattice::{ImageOffset, Lattice};
use crate::math::Vec3;
use crate::params::Am1Parameters;
use crate::pbc::ewald::{q_folds_to_gamma, PhasedDelta};
use crate::system::Molecule;
use std::collections::HashSet;

/// Images are summed explicitly out to this multiple of the pair list's cutoff.
const REACH: f64 = 3.0;

/// Fraction of that radius at which the switch to the continuum begins. A wide switch is what lets a
/// lattice sum and its integral agree.
const SWITCH_START: f64 = 1.0 / 3.0;

/// Reference length (Bohr) of the logarithm in three dimensions; `ln 1 = 0` adds nothing of its own.
const REFERENCE: f64 = 1.0;

/// The tail for the atoms of one structure.
#[derive(Clone, Debug)]
pub(crate) struct KlopmanOhnoTail {
    rho: Vec<f64>,
    lattice: Lattice,
    /// Every translation any pair can need, and the share of the kernel the pair list has already
    /// taken there: one or nothing.
    images: Vec<(Vec3, f64)>,
    inner: f64,
    outer: f64,
    /// The continuum beyond the switch is `c2·(−η²/2) + c4·(3η⁴/8)`.
    c2: f64,
    c4: f64,
}

/// `γ_η(r) − 1/r` under the switch, less the share `listed` of it, with its first two derivatives.
#[inline]
fn kernel(r: f64, listed: f64, eta2: f64, inner: f64, outer: f64) -> [f64; 3] {
    let s2 = r * r + eta2;
    let g = 1.0 / s2.sqrt();
    let g3 = g / s2;
    let i = 1.0 / r;
    // Written as one fraction: the difference of two nearly equal numbers loses its digits.
    let f = -eta2 * g * i / (r + s2.sqrt());
    let f1 = -r * g3 + i * i;
    let f2 = 3.0 * r * r * g3 / s2 - g3 - 2.0 * i * i * i;
    let [w, w1, w2] = switch(r, inner, outer);
    let w = w - listed;
    [w * f, w1 * f + w * f1, w2 * f + 2.0 * w1 * f1 + w * f2]
}

/// Quintic switch, one below `a` and zero above `b`, with its first two derivatives.
#[inline]
fn switch(r: f64, a: f64, b: f64) -> [f64; 3] {
    if r <= a {
        return [1.0, 0.0, 0.0];
    }
    if r >= b {
        return [0.0; 3];
    }
    let h = b - a;
    let x = (r - a) / h;
    let y = 1.0 - x;
    [
        1.0 - x * x * x * (10.0 + x * (-15.0 + 6.0 * x)),
        -30.0 * x * x * y * y / h,
        -60.0 * x * y * (1.0 - 2.0 * x) / (h * h),
    ]
}

/// `∫_a^∞ (1 − w(r)) r^{-n} dr` with `w` the switch. For `n = 1` only the part below `b`: the rest is
/// the logarithm that [`REFERENCE`] cuts.
fn moment(n: i32, a: f64, b: f64) -> f64 {
    const PANELS: usize = 1024;
    let h = (b - a) / PANELS as f64;
    let f = |r: f64| (1.0 - switch(r, a, b)[0]) * r.powi(-n);
    let mut sum = f(a) + f(b);
    for k in 1..PANELS {
        sum += if k % 2 == 1 { 4.0 } else { 2.0 } * f(a + h * k as f64);
    }
    let far = if n == 1 {
        0.0
    } else {
        b.powi(1 - n) / (n - 1) as f64
    };
    sum * h / 3.0 + far
}

impl KlopmanOhnoTail {
    /// `cutoff` is the declared one of the pair list, which holds every translation up to it.
    pub(crate) fn new(
        molecule: &Molecule,
        params: &Am1Parameters,
        cutoff: f64,
    ) -> Result<Option<Self>> {
        let Some(lattice) = molecule.cell else {
            return Ok(None);
        };
        if lattice.n_periodic() == 0 || lattice.measure() < 1.0e-12 || cutoff < 1.0e-6 {
            return Ok(None);
        }
        let rho = molecule
            .atoms
            .iter()
            .map(|a| params.element(a.z).map(|e| e.rho0))
            .collect::<Result<Vec<_>>>()?;
        let at = |i: usize| molecule.atoms[i].position;
        let n = molecule.atoms.len();
        let spread = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| (at(i) - at(j)).norm())
            .fold(0.0_f64, f64::max);
        let outer = REACH * cutoff;
        let inner = SWITCH_START * outer;
        let images = lattice
            .image_offsets(outer + spread)
            .into_iter()
            .map(|o| lattice.translation(o))
            .map(|t| (t, f64::from(t.norm() <= cutoff)))
            .collect();
        let measure = lattice.measure();
        let pi = std::f64::consts::PI;
        let m = |n: i32| moment(n, inner, outer);
        let (c2, c4) = match lattice.n_periodic() {
            3 => (
                4.0 * pi * (m(1) + (REFERENCE / outer).ln()),
                4.0 * pi * m(3),
            ),
            2 => (2.0 * pi * m(2), 2.0 * pi * m(4)),
            _ => (2.0 * m(3), 2.0 * m(5)),
        };
        Ok(Some(Self {
            rho,
            lattice,
            images,
            inner,
            outer,
            c2: c2 / measure,
            c4: c4 / measure,
        }))
    }

    fn eta2(&self, a: usize, b: usize) -> f64 {
        (self.rho[a] + self.rho[b]).powi(2)
    }

    /// The continuum beyond the switch, `q = 0` only.
    fn continuum(&self, eta2: f64) -> f64 {
        -0.5 * eta2 * self.c2 + 0.375 * eta2 * eta2 * self.c4
    }

    /// The images that contribute at separation `d`: their translations, vectors, distances and
    /// kernels.
    fn near(&self, eta2: f64, d: Vec3) -> impl Iterator<Item = (Vec3, Vec3, f64, [f64; 3])> + '_ {
        self.images.iter().filter_map(move |&(t, listed)| {
            let r = d + t;
            let dist = r.norm();
            // The pair list has all of it where the switch has not begun, and nobody has any where
            // it is over.
            let nothing =
                (listed > 0.0 && dist <= self.inner) || (listed == 0.0 && dist >= self.outer);
            (!nothing).then(|| {
                let k = kernel(dist, listed, eta2, self.inner, self.outer);
                (t, r, dist, k.map(|x| AM1_EV * x))
            })
        })
    }

    /// The tail between atoms `a` and `b` at `d = R_b − R_a`, eV.
    pub(crate) fn value(&self, a: usize, b: usize, d: Vec3) -> f64 {
        let eta2 = self.eta2(a, b);
        let sum: f64 = self.near(eta2, d).map(|(.., [f, _, _])| f).sum();
        sum + AM1_EV * self.continuum(eta2)
    }

    /// `∂/∂d`, eV/Bohr.
    pub(crate) fn gradient(&self, a: usize, b: usize, d: Vec3) -> Vec3 {
        let eta2 = self.eta2(a, b);
        self.near(eta2, d)
            .fold(Vec3::zero(), |g, (_, r, dist, [_, f1, _])| {
                g + r * (f1 / dist)
            })
    }

    /// `∂²/∂d∂d`, eV/Bohr².
    pub(crate) fn hessian(&self, a: usize, b: usize, d: Vec3) -> [[f64; 3]; 3] {
        let eta2 = self.eta2(a, b);
        let mut h = [[0.0; 3]; 3];
        for (_, r, dist, [_, f1, f2]) in self.near(eta2, d) {
            add_radial(&mut h, r, dist, f1, f2);
        }
        h
    }

    /// The derivative by a strain of the atoms and the lattice together, eV.
    pub(crate) fn strain(&self, a: usize, b: usize, d: Vec3) -> [[f64; 3]; 3] {
        let eta2 = self.eta2(a, b);
        // `∂ ln(measure)/∂ε` is the projector on the periodic directions.
        let projector = self.lattice.periodic_projector();
        let c = AM1_EV * self.continuum(eta2);
        let mut s = projector.map(|row| row.map(|p| -p * c));
        for (_, r, dist, [_, f1, _]) in self.near(eta2, d) {
            let f = f1 / dist;
            let v = r.to_array();
            for i in 0..3 {
                for j in 0..3 {
                    s[i][j] += f * v[i] * v[j];
                }
            }
        }
        s
    }

    /// The same with every image carrying `e^{iq·T}`: added to `out`, which is in eV.
    pub(crate) fn add_phased(&self, out: &mut PhasedDelta, q: Vec3, a: usize, b: usize, d: Vec3) {
        let eta2 = self.eta2(a, b);
        for (t, r, dist, [f, f1, f2]) in self.near(eta2, d) {
            let (sin, cos) = q.dot(t).sin_cos();
            let phase = [cos, sin];
            let mut h = [[0.0; 3]; 3];
            add_radial(&mut h, r, dist, f1, f2);
            let v = r.to_array();
            for (part, p) in phase.iter().enumerate() {
                out.value[part] += p * f;
                for i in 0..3 {
                    out.gradient[i][part] += p * f1 * v[i] / dist;
                    for j in 0..3 {
                        out.hessian[i][j][part] += p * h[i][j];
                    }
                }
            }
        }
        if q_folds_to_gamma(&self.lattice, q) {
            out.value[0] += AM1_EV * self.continuum(eta2);
        }
    }
}

/// The images missing from the pair list as the higher multipoles of NDDO see them, beyond what
/// [`crate::pbc::surface`] already sums for point dipoles.
///
/// A charge and a dipole:
///
/// NDDO's dipole is two charges `±1/2D` a distance `2D` apart, softened like the monopoles:
///
/// ```text
/// F(r) = r̂·{ [1/√((r+D)² + η²) − 1/√((r−D)² + η²)]/2D + 1/r² },      η = ρ¹_b + ρ⁰_a
/// ```
///
/// is the difference from a point dipole. It falls as `r⁻⁴` and its lattice sum converges, but a pair
/// list that keeps the images with `|T| < r_c` is a sphere about one atom and off centre for the
/// other, and that leaves a field of order `r_c⁻²` which the crystal's symmetry forbids: a
/// polarization, and forces up to 0.03 eV/Å, at every site of zincblende AlP.
///
/// The other two that reach that order are even in the separation, so within a cell they are
/// constants: a charge and the p shell's quadrupole, and two dipoles. They carry no force. Without
/// them energies were known to `r_c⁻²`, some meV per cell, and jumped by that much when a longer pair
/// list was needed.
#[derive(Clone, Debug)]
pub(crate) struct MultipoleTail {
    /// Translations outside the pair list and their weight under the switch.
    images: Vec<(Vec3, f64)>,
    projector: [[f64; 3]; 3],
    /// `measure⁻¹ × ∫ (1 − w) dV` over the periodic directions, as nodes and weights.
    beyond: Vec<(f64, f64)>,
    n_periodic: usize,
}

/// One kind of dipole seen by one kind of charge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SoftDipole {
    pub(crate) arm: f64,
    pub(crate) eta: f64,
}

impl SoftDipole {
    /// `h(r)` in `F(r) = r̂ h(r)`, with its first two derivatives.
    fn radial(&self, r: f64) -> [f64; 3] {
        let e2 = self.eta * self.eta;
        let branch = |x: f64| {
            let g = 1.0 / (x * x + e2).sqrt();
            let g3 = g * g * g;
            [g, -x * g3, 3.0 * x * x * g3 * g * g - g3]
        };
        let (p, m) = (branch(r + self.arm), branch(r - self.arm));
        let c = 0.5 / self.arm;
        let i2 = 1.0 / (r * r);
        [
            c * (p[0] - m[0]) + i2,
            c * (p[1] - m[1]) - 2.0 * i2 / r,
            c * (p[2] - m[2]) + 6.0 * i2 * i2,
        ]
    }
}

/// An interaction of two multipoles that is even in the separation: along it and across it.
pub(crate) trait Even {
    /// The coefficients of `r̂r̂` and of `1 − r̂r̂`.
    fn components(&self, r: f64) -> [f64; 2];
}

/// What an electron in the p shell of one atom has from a unit charge of another beyond the
/// monopoles, NDDO's linear quadrupoles of charges `¼, −½, ¼` over a length `4Q`, less the point
/// quadrupole `Q² ∇∇(1/r)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Quadrupole {
    pub(crate) arm: f64,
    pub(crate) eta: f64,
}

impl Even for Quadrupole {
    fn components(&self, r: f64) -> [f64; 2] {
        let e2 = self.eta * self.eta;
        let g = |x2: f64| 1.0 / (x2 + e2).sqrt();
        let q = 2.0 * self.arm;
        let middle = 0.5 * g(r * r);
        let point = self.arm * self.arm * r.powi(-3);
        [
            0.25 * (g((r + q) * (r + q)) + g((r - q) * (r - q))) - middle - 2.0 * point,
            0.5 * g(r * r + q * q) - middle + point,
        ]
    }
}

/// Two unit dipoles of NDDO's extent less two point dipoles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DipolePair {
    pub(crate) arms: [f64; 2],
    pub(crate) eta: f64,
}

impl Even for DipolePair {
    fn components(&self, r: f64) -> [f64; 2] {
        let e2 = self.eta * self.eta;
        let g = |x2: f64| 1.0 / (x2 + e2).sqrt();
        let [a, b] = self.arms;
        let (d, s) = (a - b, a + b);
        let line = |x: f64| g((r + x) * (r + x)) + g((r - x) * (r - x));
        let i3 = r.powi(-3);
        [
            0.25 * (line(d) - line(s)) / (a * b) + 2.0 * i3,
            0.5 * (g(r * r + d * d) - g(r * r + s * s)) / (a * b) - i3,
        ]
    }
}

type C = [f64; 2];

/// `Σ_T e^{iq·T} F(d + T)`, its Jacobian `∂F_k/∂d_l` and the contraction `w·∂²F/∂d∂d`, eV.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PhasedField {
    pub(crate) value: [C; 3],
    pub(crate) jacobian: [[C; 3]; 3],
    pub(crate) second: [[C; 3]; 3],
}

impl MultipoleTail {
    /// `listed` are the images of the pair list, which are left out, and `cutoff` its radius.
    pub(crate) fn new(lattice: &Lattice, cutoff: f64, listed: &[ImageOffset]) -> Self {
        let listed: HashSet<ImageOffset> = listed.iter().copied().collect();
        let outer = REACH * cutoff;
        let inner = SWITCH_START * outer;
        let images = lattice
            .image_offsets(outer)
            .into_iter()
            .filter(|o| !listed.contains(o))
            .map(|o| lattice.translation(o))
            .map(|t| (t, switch(t.norm(), inner, outer)[0]))
            .collect();
        let n = lattice.n_periodic();
        let pi = std::f64::consts::PI;
        let shell = |r: f64| match n {
            3 => 4.0 * pi * r * r,
            2 => 2.0 * pi * r,
            _ => 2.0,
        } / lattice.measure();
        // Simpson in 1/r, which reaches infinity in finitely many steps.
        const PANELS: usize = 256;
        let h = 1.0 / (inner * PANELS as f64);
        let beyond = (1..=PANELS)
            .map(|k| {
                let r = 1.0 / (h * k as f64);
                let simpson = match k {
                    PANELS => 1.0,
                    k if k % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                let w = simpson * h / 3.0 * r * r * shell(r);
                (r, w * (1.0 - switch(r, inner, outer)[0]))
            })
            .collect();
        Self {
            images,
            projector: lattice.periodic_projector(),
            beyond,
            n_periodic: n,
        }
    }

    /// `∂F_k/∂d_l` of the whole tail at `d = 0`, eV. There `F` itself vanishes, and a cell is small
    /// compared with the distance to the nearest image left out, so this is all that is needed.
    pub(crate) fn slope(&self, kind: SoftDipole) -> [[f64; 3]; 3] {
        let mut s = [[0.0; 3]; 3];
        for &(t, w) in &self.images {
            let r = t.norm();
            let [h, h1, _] = kind.radial(r);
            add_radial(&mut s, t, r, w * h, w * h1);
        }
        // The average of `r̂r̂` over directions within the lattice is the projector over its rank.
        let (mut along, mut all) = (0.0, 0.0);
        for &(r, w) in &self.beyond {
            let [h, h1, _] = kind.radial(r);
            all += w * h / r;
            along += w * (h1 - h / r) / self.n_periodic as f64;
        }
        for (i, row) in s.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += along * self.projector[i][j] + if i == j { all } else { 0.0 };
                *v *= AM1_EV;
            }
        }
        s
    }

    /// The tail of an even interaction at `d = 0`, eV. Its slope vanishes there.
    pub(crate) fn even(&self, kind: &impl Even) -> [[f64; 3]; 3] {
        let mut s = [[0.0; 3]; 3];
        for &(t, w) in &self.images {
            let r = t.norm();
            let [along, across] = kind.components(r);
            let u = (t / r).to_array();
            for i in 0..3 {
                for j in 0..3 {
                    s[i][j] += w * (along - across) * u[i] * u[j];
                }
                s[i][i] += w * across;
            }
        }
        let (mut planar, mut all) = (0.0, 0.0);
        for &(r, w) in &self.beyond {
            let [along, across] = kind.components(r);
            all += w * across;
            planar += w * (along - across) / self.n_periodic as f64;
        }
        for (i, row) in s.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += planar * self.projector[i][j] + if i == j { all } else { 0.0 };
                *v *= AM1_EV;
            }
        }
        s
    }

    /// [`Self::even`] with every image carrying `e^{iq·T}`, at separation `d`.
    pub(crate) fn even_phased(&self, kind: &impl Even, q: Vec3, d: Vec3) -> [[C; 3]; 3] {
        let mut out = [[[0.0; 2]; 3]; 3];
        for &(t, w) in &self.images {
            let r = (d + t).norm();
            let [along, across] = kind.components(r).map(|x| x * w * AM1_EV);
            let u = ((d + t) / r).to_array();
            let (sin, cos) = q.dot(t).sin_cos();
            for i in 0..3 {
                for j in 0..3 {
                    let v = (along - across) * u[i] * u[j] + if i == j { across } else { 0.0 };
                    out[i][j][0] += cos * v;
                    out[i][j][1] += sin * v;
                }
            }
        }
        out
    }

    /// The tail with every image carrying `e^{iq·T}`, at separation `d`; `w` contracts the second
    /// derivative. For `q` that does not fold to Γ.
    pub(crate) fn phased(&self, kind: SoftDipole, q: Vec3, d: Vec3, w: Vec3) -> PhasedField {
        let mut out = PhasedField::default();
        let wa = w.to_array();
        for &(t, weight) in &self.images {
            let rv = d + t;
            let r = rv.norm();
            let [h, h1, h2] = kind.radial(r).map(|x| x * weight * AM1_EV);
            let g = h / r;
            let g1 = (h1 - g) / r;
            let g2 = (h2 - 2.0 * g1) / r;
            let v = rv.to_array();
            let along = w.dot(rv);
            let (sin, cos) = q.dot(t).sin_cos();
            for (part, p) in [cos, sin].into_iter().enumerate() {
                for i in 0..3 {
                    out.value[i][part] += p * g * v[i];
                    out.jacobian[i][i][part] += p * g;
                    out.second[i][i][part] += p * along * g1 / r;
                    for j in 0..3 {
                        let rr = v[i] * v[j] / r;
                        out.jacobian[i][j][part] += p * g1 * rr;
                        out.second[i][j][part] += p
                            * (g1 * (wa[i] * v[j] + wa[j] * v[i]) / r
                                + along * (g2 - g1 / r) * rr / r);
                    }
                }
            }
        }
        out
    }
}

/// Add the second derivatives of a radial function with first and second derivatives `f1`, `f2`.
#[inline]
fn add_radial(h: &mut [[f64; 3]; 3], r: Vec3, dist: f64, f1: f64, f2: f64) {
    let u = (r * (1.0 / dist)).to_array();
    for i in 0..3 {
        for j in 0..3 {
            h[i][j] += (f2 - f1 / dist) * u[i] * u[j];
        }
        h[i][i] += f1 / dist;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Atom;

    fn pair(cell: Lattice) -> (Molecule, Am1Parameters) {
        let atom = |z, x, y, w| Atom {
            z,
            position: Vec3::new(x, y, w),
        };
        let molecule = Molecule::new(vec![atom(8, 0.0, 0.0, 0.0), atom(1, 1.1, -0.7, 0.9)]);
        (molecule.with_cell(cell), Am1Parameters::standard().unwrap())
    }

    fn cells() -> [Lattice; 3] {
        let (a, b, c) = (
            Vec3::new(9.0, 0.0, 0.0),
            Vec3::new(2.0, 8.0, 0.0),
            Vec3::new(1.0, -1.5, 10.0),
        );
        [
            [true, true, true],
            [true, true, false],
            [true, false, false],
        ]
        .map(|p| Lattice::from_vectors(a, b, c, p).unwrap())
    }

    /// Pair list and tail together must not depend on where the one hands over to the other.
    #[test]
    fn the_sum_does_not_depend_on_the_cutoff() {
        for cell in cells() {
            let (molecule, params) = pair(cell);
            let d = molecule.atoms[1].position;
            let total = |cutoff: f64| {
                let tail = KlopmanOhnoTail::new(&molecule, &params, cutoff)
                    .unwrap()
                    .unwrap();
                let eta2 = tail.eta2(0, 1);
                let listed: f64 = cell
                    .image_offsets(cutoff)
                    .into_iter()
                    .map(|o| (d + cell.translation(o)).norm())
                    .map(|r| 1.0 / (r * r + eta2).sqrt() - 1.0 / r)
                    .sum();
                AM1_EV * listed + tail.value(0, 1, d)
            };
            let (near, far) = (total(25.0), total(50.0));
            assert!(
                (near - far).abs() < 2.0e-5,
                "{}D: {near} at 25 Bohr, {far} at 50",
                cell.n_periodic()
            );
        }
    }

    /// The field of the images left out, against the same sum taken to a much larger radius.
    #[test]
    fn the_dipole_tail_is_the_rest_of_the_lattice() {
        let kind = SoftDipole { arm: 1.4, eta: 3.1 };
        for cell in cells() {
            let d = Vec3::new(1.1, -0.7, 0.9);
            // What a sphere of images about the charge leaves for the dipole, plus the tail.
            let field = |cutoff: f64| {
                let mut f = Vec3::zero();
                for o in cell.image_offsets(cutoff) {
                    let r = d + cell.translation(o);
                    f += r * (AM1_EV * kind.radial(r.norm())[0] / r.norm());
                }
                let s = MultipoleTail::new(&cell, cutoff, &cell.image_offsets(cutoff)).slope(kind);
                let row = |r: [f64; 3]| Vec3::new(r[0], r[1], r[2]).dot(d);
                (f, f + Vec3::new(row(s[0]), row(s[1]), row(s[2])))
            };
            let ((bare, near), (_, far)) = (field(30.0), field(90.0));
            let (missing, left) = ((bare - far).norm(), (near - far).norm());
            assert!(
                left < 0.05 * missing || left < 1.0e-9,
                "{}D: {missing:e} missing, {left:e} left",
                cell.n_periodic()
            );
        }
    }

    /// The even interactions: images in the list and tail together do not depend on the list.
    #[test]
    fn the_even_tails_are_the_rest_of_the_lattice() {
        let quadrupole = Quadrupole { arm: 0.8, eta: 3.1 };
        let dipoles = DipolePair {
            arms: [1.4, 0.9],
            eta: 2.7,
        };
        fn check(cell: &Lattice, kind: &impl Even) {
            let total = |cutoff: f64| {
                let list = cell.image_offsets(cutoff);
                let mut s = [[0.0; 3]; 3];
                for o in list.iter().filter(|o| !o.is_origin()) {
                    let t = cell.translation(*o);
                    let r = t.norm();
                    let [along, across] = kind.components(r).map(|x| x * AM1_EV);
                    let u = (t / r).to_array();
                    for i in 0..3 {
                        for j in 0..3 {
                            s[i][j] += (along - across) * u[i] * u[j];
                        }
                        s[i][i] += across;
                    }
                }
                let bare = s;
                let tail = MultipoleTail::new(cell, cutoff, &list).even(kind);
                for i in 0..3 {
                    for j in 0..3 {
                        s[i][j] += tail[i][j];
                    }
                }
                (bare, s)
            };
            let ((bare, near), (_, far)) = (total(30.0), total(90.0));
            let worst = |x: [[f64; 3]; 3]| {
                (0..9).fold(0.0_f64, |m, k| {
                    m.max((x[k / 3][k % 3] - far[k / 3][k % 3]).abs())
                })
            };
            let (missing, left) = (worst(bare), worst(near));
            assert!(
                left < 0.02 * missing,
                "{}D: {missing:e} missing, {left:e} left",
                cell.n_periodic()
            );
        }
        for cell in cells() {
            check(&cell, &quadrupole);
            check(&cell, &dipoles);
        }
    }

    #[test]
    fn the_phased_dipole_derivatives_are_those_of_the_field() {
        let kind = SoftDipole { arm: 1.4, eta: 3.1 };
        let tail = MultipoleTail::new(&cells()[0], 20.0, &cells()[0].image_offsets(20.0));
        let (q, d, w) = (
            Vec3::new(0.11, 0.07, -0.05),
            Vec3::new(1.1, -0.7, 0.9),
            Vec3::new(0.3, 0.8, -0.4),
        );
        let at = |x: Vec3| tail.phased(kind, q, x, w);
        let here = at(d);
        let step = 1.0e-3;
        for (l, e) in [
            Vec3::new(step, 0.0, 0.0),
            Vec3::new(0.0, step, 0.0),
            Vec3::new(0.0, 0.0, step),
        ]
        .into_iter()
        .enumerate()
        {
            let (up, down) = (at(d + e), at(d - e));
            for part in 0..2 {
                for k in 0..3 {
                    let fd = (up.value[k][part] - down.value[k][part]) / (2.0 * step);
                    assert!((here.jacobian[k][l][part] - fd).abs() < 1.0e-10);
                    let wj = |f: &PhasedField| {
                        (0..3)
                            .map(|m| w.to_array()[m] * f.jacobian[m][k][part])
                            .sum::<f64>()
                    };
                    let fd = (wj(&up) - wj(&down)) / (2.0 * step);
                    assert!((here.second[k][l][part] - fd).abs() < 1.0e-10);
                }
            }
        }
    }

    #[test]
    fn the_derivatives_are_those_of_the_value() {
        for cell in cells() {
            let (molecule, params) = pair(cell);
            let tail = KlopmanOhnoTail::new(&molecule, &params, 25.0)
                .unwrap()
                .unwrap();
            let d = molecule.atoms[1].position;
            let q = Vec3::new(0.11, 0.07, -0.05);
            let phased = |d: Vec3| {
                let mut out = PhasedDelta::default();
                tail.add_phased(&mut out, q, 0, 1, d);
                out
            };
            let (g, h, at_q) = (tail.gradient(0, 1, d), tail.hessian(0, 1, d), phased(d));
            let step = 1.0e-3;
            for (i, e) in [
                Vec3::new(step, 0.0, 0.0),
                Vec3::new(0.0, step, 0.0),
                Vec3::new(0.0, 0.0, step),
            ]
            .into_iter()
            .enumerate()
            {
                let central = |hi: f64, lo: f64| (hi - lo) / (2.0 * step);
                let fd = central(tail.value(0, 1, d + e), tail.value(0, 1, d - e));
                assert!((g.to_array()[i] - fd).abs() < 1.0e-9);
                let (up, down) = (tail.gradient(0, 1, d + e), tail.gradient(0, 1, d - e));
                let (pu, pd) = (phased(d + e), phased(d - e));
                for j in 0..3 {
                    let fd = central(up.to_array()[j], down.to_array()[j]);
                    assert!((h[i][j] - fd).abs() < 1.0e-9);
                    for part in 0..2 {
                        let fd = central(pu.gradient[j][part], pd.gradient[j][part]);
                        assert!((at_q.hessian[i][j][part] - fd).abs() < 1.0e-9);
                    }
                }
                for part in 0..2 {
                    let fd = central(pu.value[part], pd.value[part]);
                    assert!((at_q.gradient[i][part] - fd).abs() < 1.0e-9);
                }
            }
        }
    }

    #[test]
    fn the_strain_is_that_of_the_value() {
        for cell in cells() {
            let (molecule, params) = pair(cell);
            let at = |i: usize, j: usize, e: f64| {
                let bend = |v: Vec3| {
                    let mut a = v.to_array();
                    a[i] += e * v.to_array()[j];
                    Vec3::new(a[0], a[1], a[2])
                };
                let c = cell.cell.col.map(bend);
                let mut m = molecule.clone();
                for atom in &mut m.atoms {
                    atom.position = bend(atom.position);
                }
                m.cell = Some(Lattice::from_vectors(c[0], c[1], c[2], cell.periodic).unwrap());
                let d = m.atoms[1].position;
                let tail = KlopmanOhnoTail::new(&m, &params, 25.0).unwrap().unwrap();
                // Images move across the edge of the pair list under the strain, so that the sum
                // of both parts is what is smooth.
                let eta2 = tail.eta2(0, 1);
                let listed: f64 = m
                    .cell
                    .unwrap()
                    .image_offsets(25.0)
                    .into_iter()
                    .map(|o| (d + m.cell.unwrap().translation(o)).norm())
                    .map(|r| 1.0 / (r * r + eta2).sqrt() - 1.0 / r)
                    .sum();
                AM1_EV * listed + tail.value(0, 1, d)
            };
            let tail = KlopmanOhnoTail::new(&molecule, &params, 25.0)
                .unwrap()
                .unwrap();
            let d = molecule.atoms[1].position;
            let mut s = tail.strain(0, 1, d);
            let eta2 = tail.eta2(0, 1);
            for o in cell.image_offsets(25.0) {
                let r = d + cell.translation(o);
                let dist = r.norm();
                let f = AM1_EV * (dist.powi(-2) - dist * (dist * dist + eta2).powf(-1.5)) / dist;
                let v = r.to_array();
                for i in 0..3 {
                    for j in 0..3 {
                        s[i][j] += f * v[i] * v[j];
                    }
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    let fd = (at(i, j, 1.0e-4) - at(i, j, -1.0e-4)) / 2.0e-4;
                    assert!((s[i][j] - fd).abs() < 1.0e-6, "{i}{j}: {} {fd}", s[i][j]);
                }
            }
        }
    }
}
