// SPDX-License-Identifier: GPL-3.0-or-later

//! What every periodic calculation does to its input before anything is summed.
//!
//! A crystal does not know which image of each atom a file happens to list, but a truncated
//! lattice sum does: images are kept or dropped by the length of the lattice translation, so an
//! atom stored one cell over is paired with a different set. Through 0.2.3 that was visible in
//! the answer — wrapping the atoms of a 6 Å water crystal into the cell moved its energy by
//! 0.03 eV, and in any cell longer than the cutoff a bond across the boundary simply vanished.
//!
//! [`prepare`] removes the freedom. It is idempotent, so an entry point that calls another one
//! (or is handed a result computed by one) sees the same structure and the same cutoffs.
//!
//! 1. **Compact images.** Atoms are shifted by lattice vectors so that each sits next to its
//!    nearest neighbour ([`compact`]). The result does not depend on the images supplied, up to
//!    one common translation, which nothing depends on.
//! 2. **A sufficient real-space cutoff.** Raised if necessary so that every pair closer than the
//!    interaction range is inside it.
//! 3. **An exchange cutoff the k-mesh supports.** See [`exchange_limit`].

use crate::error::{Am1Error, Result};
use crate::lattice::{ImageOffset, Lattice};
use crate::pbc::kpoints::KPoint;
use crate::system::Molecule;

/// Distance (Bohr) beyond which overlap and the short-ranged core terms are negligible.
const SHORT_RANGE: f64 = 20.0;

/// Atoms closer than this (Bohr) are the same atom listed twice.
const COINCIDENT: f64 = 0.2;

/// The truncations a periodic calculation runs with, after [`prepare`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cutoffs {
    pub realspace: f64,
    pub exchange: Option<f64>,
}

/// The same crystal with every atom moved to the periodic image nearest its neighbours.
///
/// Prim's algorithm over minimum-image distances: starting from atom 0 where it stands, the atom
/// closest to those already placed is added at the image where it is closest. Only distances
/// enter, and those are properties of the crystal.
///
/// Also the place where two atoms on one site are caught, whichever images they are listed in.
///
/// Returns the structure and the lattice translation added to each atom.
pub(crate) fn compact(molecule: &Molecule) -> Result<(Molecule, Vec<ImageOffset>)> {
    let mut out = molecule.clone();
    let n = molecule.atoms.len();
    let mut shifts = vec![ImageOffset::origin(); n];
    let Some(cell) = molecule.cell.filter(|c| c.n_periodic() > 0) else {
        return Ok((out, shifts));
    };
    let mut placed = vec![false; n];
    // Nearest placed atom and the distance to it.
    let mut nearest = vec![(f64::INFINITY, 0_usize); n];
    let mut current = 0;
    placed[0] = true;
    for _ in 1..n {
        let here = out.atoms[current].position;
        for i in 0..n {
            if placed[i] {
                continue;
            }
            let r = cell.minimum_image(molecule.atoms[i].position - here).norm();
            if r < COINCIDENT {
                return Err(coincident(current, i, r));
            }
            // The margin keeps a symmetric tie from being decided by round-off.
            if r < nearest[i].0 - 1.0e-7 {
                nearest[i] = (r, current);
            }
        }
        let mut next = None;
        for i in 0..n {
            if !placed[i] && next.is_none_or(|j: usize| nearest[i].0 < nearest[j].0 - 1.0e-7) {
                next = Some(i);
            }
        }
        let Some(i) = next else { break };
        let anchor = out.atoms[nearest[i].1].position;
        let (_, offset) = cell.minimum_image_with_offset(out.atoms[i].position - anchor);
        if !offset.is_origin() {
            shifts[i] = offset.negated();
            out.atoms[i].position += cell.translation(shifts[i]);
        }
        placed[i] = true;
        current = i;
    }
    Ok((out, shifts))
}

fn coincident(i: usize, j: usize, r: f64) -> Am1Error {
    Am1Error::InvalidInput(format!(
        "atoms {i} and {j} are {:.4} angstrom apart, counting periodic images: the same atom \
         listed twice, usually one on a cell face repeated on the opposite face",
        r * crate::constants::BOHR_TO_ANGSTROM
    ))
}

/// Refuse a molecule with two atoms on one site.
pub(crate) fn check_molecular_distances(molecule: &Molecule) -> Result<()> {
    for (i, a) in molecule.atoms.iter().enumerate() {
        for (j, b) in molecule.atoms.iter().enumerate().skip(i + 1) {
            let r = (b.position - a.position).norm();
            if r < COINCIDENT {
                return Err(coincident(i, j, r));
            }
        }
    }
    Ok(())
}

/// The k points that a density is sampled on, as far as they say over what distance it repeats.
#[derive(Clone, Copy)]
pub(crate) enum Sampling<'a> {
    /// A regular mesh: it repeats every so many cells along each axis.
    Mesh([usize; 3]),
    /// A list, whose repeats follow from the points themselves.
    List(&'a [KPoint]),
}

/// The shortest translation up to `reach` over which a density sampled on `points` repeats.
///
/// `P(0, T) = Σ_k w_k Re[e^{−ik·T} P(k)]`: shifting `T` by `S` turns the term of `k` by `k·S`, and if that
/// is the same for every point, whatever its size, no element of the density is told from its copy
/// `S` away. How much of an element comes back is `|Σ_k w_k cos(k·S)|`: all or nothing for a mesh, however
/// it is folded or shifted, and anything between for a list that is none. A tenth
/// counts as a repeat: two points with a third of each element back in the next cell were 9 eV too low.
fn shortest_repeat(cell: &Lattice, points: &[KPoint], reach: f64) -> Option<f64> {
    let all: f64 = points.iter().map(|k| k.weight).sum();
    let repeats = |t: &ImageOffset| {
        let part = |k: &KPoint| -> f64 {
            let along = k.fractional.iter().zip(t.n);
            let turns: f64 = along.map(|(k, n)| k * f64::from(n)).sum();
            k.weight * (std::f64::consts::TAU * turns).cos()
        };
        points.iter().map(part).sum::<f64>().abs() > 0.1 * all
    };
    let nearest_first = cell.image_offsets(reach);
    let found = nearest_first
        .iter()
        .find(|t| !t.is_origin() && repeats(t))?;
    Some(cell.translation(*found).norm())
}

pub(crate) fn longest_copy(exchange: Option<f64>, realspace: f64) -> f64 {
    2.0 * exchange.unwrap_or(realspace).min(realspace) + 1.0
}

/// The longest exchange cutoff (Bohr) a k-mesh supports: half the shortest repeat distance of its
/// Born–von Kármán cell.
///
/// Sampled on `N` k points, the density matrix `P(0, T)` is periodic in `T` with period `N`
/// cells: `P(0, T + N) = P(0, T)`. Every element appears in the exchange sum once per copy that
/// lies inside the cutoff, and only the nearest copy is real. If `|r| < r_c` and `|r + L| < r_c`
/// for a repeat vector `L`, then `|L| < 2 r_c`; so `r_c ≤ |L|_min / 2` is exactly the condition
/// for no element to be counted twice. It is not a matter of accuracy: with the 0.2.3 defaults,
/// one water molecule in a 6 Å cube at Γ came out 138 eV too low, converged, without a warning.
///
/// `None` for a list that does not repeat within `reach`.
pub(crate) fn exchange_limit(cell: &Lattice, sampling: Sampling, reach: f64) -> Option<f64> {
    let repeat = match sampling {
        Sampling::Mesh(n) => cell.repeated(n).shortest_translation(),
        Sampling::List(points) => shortest_repeat(cell, points, reach),
    };
    repeat.map(|l| 0.5 * l)
}

/// Compact images and effective cutoffs. See the module documentation.
///
/// `limit` is `limit_exchange_to_mesh` of the options. A mesh so coarse that the limited cutoff
/// would cut through chemical bonds is an error: no choice of cutoff gives a meaningful energy
/// there, and the remedy is more k points.
pub(crate) fn prepare(
    molecule: &Molecule,
    realspace: f64,
    exchange: Option<f64>,
    limit: bool,
    sampling: Sampling,
) -> Result<(Molecule, Cutoffs)> {
    molecule.validate()?;
    let Some(cell) = molecule.cell.filter(|c| c.n_periodic() > 0) else {
        check_molecular_distances(molecule)?;
        return Ok((
            molecule.clone(),
            Cutoffs {
                realspace,
                exchange,
            },
        ));
    };
    let (out, _) = compact(molecule)?;
    // Two atoms of a cell need be no farther apart than half its diagonal. Counting on that much
    // whether they are or not keeps the cutoff a property of the cell: were it to follow the atoms,
    // the energy would step as they move.
    let diagonal = cell
        .periodic_axes()
        .into_iter()
        .map(|i| cell.cell.col[i].norm2())
        .sum::<f64>()
        .sqrt();
    let apart = spread(&out).max(0.5 * diagonal);
    let needed = |exchange: Option<f64>| {
        // Every pair closer than the range has a translation no longer than range + spread.
        let range = exchange.unwrap_or(SHORT_RANGE).max(SHORT_RANGE);
        // In whole steps, because what is left of the cutoff's error follows it, and no force or
        // stress accounts for that.
        const GRANULARITY: f64 = 10.0;
        ((range + apart) / GRANULARITY).ceil() * GRANULARITY
    };
    let mut effective = exchange;
    if limit {
        // Close by first: a list of points that repeats at all most often does so soon, and with a cutoff
        // of a thousand Bohr there are a hundred million images to look through.
        let reach = |realspace| longest_copy(exchange, realspace);
        let longest = exchange_limit(&cell, sampling, reach(SHORT_RANGE))
            .or_else(|| exchange_limit(&cell, sampling, reach(realspace.max(needed(exchange)))))
            .unwrap_or(f64::INFINITY);
        let by_mesh = exchange.is_none_or(|rc| rc > longest);
        if by_mesh && longest.is_finite() {
            effective = Some(longest);
        }
        if let Some(cutoff) = effective {
            if let Some(bond) = bond_cut_by(&out, &cell, cutoff) {
                return Err(if by_mesh {
                    mesh_too_coarse(&cell, cutoff, bond, sampling)
                } else {
                    let to_a = crate::constants::BOHR_TO_ANGSTROM;
                    Am1Error::InvalidInput(format!(
                        "an exchange_cutoff of {cutoff} Bohr ({:.2} angstrom) cuts through a bond \
                         of {:.2} angstrom, and the energy would be meaningless",
                        cutoff * to_a,
                        bond * to_a
                    ))
                });
            }
        }
    }
    let realspace = realspace.max(needed(effective));
    // The lattice sums go out to three cutoffs.
    const MOST_IMAGES: f64 = 2.0e7;
    let r = 3.0 * realspace;
    let images = match cell.n_periodic() {
        3 => 4.2 * r * r * r,
        2 => 3.2 * r * r,
        _ => 2.0 * r,
    } / cell.measure();
    if images > MOST_IMAGES {
        return Err(Am1Error::InvalidInput(format!(
            "a realspace_cutoff of {realspace} Bohr takes in {images:.1e} images of this cell"
        )));
    }
    Ok((
        out,
        Cutoffs {
            realspace,
            exchange: effective,
        },
    ))
}

impl crate::scf::Am1Options {
    /// [`prepare`] for a Γ-point calculation: the structure and options to compute with.
    pub(crate) fn prepared(&self, molecule: &Molecule) -> Result<(Molecule, Self)> {
        self.validate()?;
        let (molecule, cutoffs) = prepare(
            molecule,
            self.realspace_cutoff,
            self.exchange_cutoff,
            self.limit_exchange_to_mesh,
            Sampling::Mesh([1; 3]),
        )?;
        let mut options = self.clone();
        (options.charge, options.multiplicity) =
            crate::scf::resolve_charge_state(&molecule, self.charge, self.multiplicity)?;
        if molecule.cell.is_some_and(|c| c.n_periodic() > 0) {
            options.realspace_cutoff = cutoffs.realspace;
            options.exchange_cutoff = cutoffs.exchange;
            // Settled, so a second pass (or a displaced geometry) keeps these cutoffs.
            options.limit_exchange_to_mesh = false;
            if options.multipole_cutoff.is_some() {
                return Err(Am1Error::InvalidInput(
                    "multipole_cutoff is for molecules. The lattice sums of a cell are already \
                     cut at realspace_cutoff and completed beyond it, and that completion counts \
                     on the full interaction inside"
                        .into(),
                ));
            }
        }
        Ok((molecule, options))
    }
}

impl crate::pbc::PbcOptions {
    pub(crate) fn sampling(&self) -> Sampling<'_> {
        match &self.kpoints {
            Some(points) => Sampling::List(points),
            None => Sampling::Mesh(self.kmesh.sizes()),
        }
    }

    /// [`prepare`] for this k-point sampling: the structure and options to compute with.
    pub(crate) fn prepared(&self, molecule: &Molecule) -> Result<(Molecule, Self)> {
        self.validate()?;
        let (molecule, cutoffs) = prepare(
            molecule,
            self.realspace_cutoff,
            self.exchange_cutoff,
            self.limit_exchange_to_mesh,
            self.sampling(),
        )?;
        let (charge, multiplicity) =
            crate::scf::resolve_charge_state(&molecule, self.charge, self.multiplicity)?;
        Ok((
            molecule,
            Self {
                charge,
                multiplicity,
                realspace_cutoff: cutoffs.realspace,
                exchange_cutoff: cutoffs.exchange,
                limit_exchange_to_mesh: false,
                ..self.clone()
            },
        ))
    }
}

/// The largest distance between two atoms of a list, images apart.
fn spread(molecule: &Molecule) -> f64 {
    let mut out = 0.0_f64;
    for (i, a) in molecule.atoms.iter().enumerate() {
        for b in &molecule.atoms[i + 1..] {
            out = out.max((a.position - b.position).norm());
        }
    }
    out
}

/// Covalent radii are not needed to a high standard here: a bond is any pair the tapered exchange
/// must not touch, and 1.25 × the sum of single-bond radii covers every bond this crate types.
///
/// The longest bond that exchange tapered to nothing at `cutoff` does not reach over in full.
fn bond_cut_by(molecule: &Molecule, cell: &Lattice, cutoff: f64) -> Option<f64> {
    let untouched = crate::hamiltonian::EXCHANGE_TAPER_START * cutoff;
    let radius =
        |z: u8| crate::constants::covalent_radius_angstrom(z) * crate::constants::ANGSTROM_TO_BOHR;
    // A bond across the edge of the cell belongs to a translation longer than it by as much as its
    // atoms are apart inside the cell.
    let widest = molecule.atoms.iter().map(|a| radius(a.z));
    let widest = 2.5 * widest.fold(0.0, f64::max);
    let images = cell.image_offsets(widest + spread(molecule) + 1.0e-6);
    let mut longest = 0.0_f64;
    for a in &molecule.atoms {
        for b in &molecule.atoms {
            let bond = 1.25 * (radius(a.z) + radius(b.z));
            for t in &images {
                let r = (b.position - a.position + cell.translation(*t)).norm();
                if r > COINCIDENT && r < bond {
                    longest = longest.max(r);
                }
            }
        }
    }
    (longest > untouched).then_some(longest)
}

/// The error for a mesh over which the density repeats so soon that a bond is cut.
fn mesh_too_coarse(cell: &Lattice, cutoff: f64, longest: f64, sampling: Sampling) -> Am1Error {
    let to_a = crate::constants::BOHR_TO_ANGSTROM;
    // More points along whichever axis has the shortest repeat, until the bond is covered. A skewed
    // cell can need more of them than the lengths of its vectors tell.
    let enough = longest / crate::hamiltonian::EXCHANGE_TAPER_START;
    let mut mesh = match sampling {
        Sampling::Mesh(n) => n.map(|n| n.max(1)),
        Sampling::List(_) => [1; 3],
    };
    for _ in 0..256 {
        if exchange_limit(cell, Sampling::Mesh(mesh), 0.0).is_none_or(|l| l >= enough) {
            break;
        }
        let repeat = |i: usize| cell.cell.col[i].norm() * mesh[i] as f64;
        let shortest = cell
            .periodic_axes()
            .into_iter()
            .min_by(|&a, &b| repeat(a).total_cmp(&repeat(b)));
        match shortest {
            Some(axis) => mesh[axis] += 1,
            None => break,
        }
    }
    let axes: Vec<String> = (0..3)
        .filter(|&i| cell.periodic[i])
        .map(|i| mesh[i].to_string())
        .collect();
    Am1Error::InvalidInput(format!(
        "the k-point sampling is too coarse for this cell: sampled on it, the density repeats every \
         {:.2} angstrom, so electron exchange can only be summed out to {:.2} angstrom, and that \
         cuts through a bond of {:.2} angstrom. The energy would be meaningless (it used to be \
         returned anyway, tens of eV too low). Use a mesh of at least {} k-points along the \
         periodic direction(s), or a supercell, and check convergence. (In Rust and Python \
         `limit_exchange_to_mesh = false` restores the unguarded sum.)",
        2.0 * cutoff * to_a,
        cutoff * to_a,
        longest * to_a,
        axes.join(" x "),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::pbc::kpoints::KMesh;

    /// A mesh given as a list repeats like the mesh: folded by time reversal, shifted, or typed with
    /// four digits.
    #[test]
    fn a_list_repeats_like_its_mesh() {
        let cell = Lattice::from_vectors(
            Vec3::new(9.0, 0.0, 0.0),
            Vec3::new(2.0, 8.0, 0.0),
            Vec3::new(1.0, -1.5, 10.0),
            [true; 3],
        )
        .unwrap();
        for n in [[2, 2, 1], [3, 2, 1], [4, 1, 5], [1, 1, 1], [6, 3, 2]] {
            for mesh in [KMesh::MonkhorstPack(n), KMesh::MonkhorstPackShifted(n)] {
                for fold in [false, true] {
                    let mut points = mesh.resolve(&cell, fold).unwrap();
                    let expected = exchange_limit(&cell, Sampling::Mesh(n), 0.0).unwrap();
                    for digits in [16, 4] {
                        let ten = 10.0_f64.powi(digits);
                        for x in points.iter_mut().flat_map(|k| &mut k.fractional) {
                            *x = (*x * ten).round() / ten;
                        }
                        let found = exchange_limit(&cell, Sampling::List(&points), 200.0).unwrap();
                        assert!(
                            (found - expected).abs() < 1.0e-9,
                            "{mesh:?} folded: {fold}, {digits} digits: {found} {expected}"
                        );
                    }
                }
            }
        }
    }

    /// All images out to twice the cutoff were listed, 10⁸ of them here, to find the first.
    #[test]
    fn a_list_is_settled_quickly_whatever_the_cutoff() {
        let cell = Lattice::cubic(8.0).unwrap();
        let atom = |z, x| crate::system::Atom {
            z,
            position: Vec3::new(x, 0.0, 0.0),
        };
        let h2 = Molecule::new(vec![atom(1, 0.0), atom(1, 1.3)]).with_cell(cell);
        let points = KMesh::MonkhorstPack([2; 3]).resolve(&cell, false).unwrap();
        let start = std::time::Instant::now();
        let found = prepare(&h2, 40.0, Some(1500.0), true, Sampling::List(&points)).unwrap();
        assert_eq!(found.1.exchange, Some(8.0));
        assert!(start.elapsed().as_secs() < 5);
    }

    /// Points along a diagonal repeat over every translation across it, and one that is on no mesh at
    /// all over none.
    #[test]
    fn a_list_that_is_no_mesh_repeats_sooner_or_never() {
        let cell = Lattice::cubic(5.0).unwrap();
        let point = |fractional| KPoint {
            fractional,
            weight: 0.25,
        };
        let diagonal: Vec<KPoint> = (0..4).map(|j| point([0.25 * f64::from(j); 3])).collect();
        let found = exchange_limit(&cell, Sampling::List(&diagonal), 100.0).unwrap();
        assert!((found - 0.5 * 50.0_f64.sqrt()).abs() < 1.0e-9, "{found}");
        // Points that are on no mesh together repeat, near enough, where most of the weight does.
        let two = |w: f64| {
            let mut points = [point([0.0; 3]), point([0.5, 0.0, 0.0])];
            (points[0].weight, points[1].weight) = (1.0 - w, w);
            points
        };
        let along = |w: f64| exchange_limit(&cell, Sampling::List(&two(w)), 5.5);
        assert!(along(0.3).is_some() && along(0.2).is_some());
        // Also where no more than a third of it does.
        let odd = [point([0.0; 3]), point([0.3137, 0.0, 0.0])];
        assert_eq!(exchange_limit(&cell, Sampling::List(&odd), 5.5), Some(2.5));
        let chain = Lattice::from_vectors(
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(0.0, 30.0, 0.0),
            Vec3::new(0.0, 0.0, 30.0),
            [true, false, false],
        )
        .unwrap();
        let quarter = [point([0.25, 0.0, 0.0])];
        assert!(exchange_limit(&chain, Sampling::List(&quarter), 6.0).is_none());
    }
}
