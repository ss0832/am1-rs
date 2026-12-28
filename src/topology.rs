// SPDX-License-Identifier: GPL-3.0-or-later

//! Molecular-graph perception from geometry: bonds (covalent-radius overlap), per-atom
//! coordination and hybridization, ring perception with **ring sizes**, AM1-BCC's idea of
//! aromaticity, delocalized-group detection, and a bond-order guess. This feeds the AM1-BCC
//! atom/bond typing in [`crate::bcc`].
//!
//! The bonds come from the geometry, their orders from the valences of the atoms with the lengths
//! as the tie-breaker (`bond_orders.rs`). It is not a full cheminformatics toolkit. What it does
//! *not* recognize it reports, rather than guessing silently — see [`Topology::warnings`].

use crate::constants::{covalent_radius_angstrom, BOHR_TO_ANGSTROM};
use crate::system::{z_to_symbol, Molecule};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
    /// A bond in a symmetric delocalized group — a carboxylate, nitro, phosphate or sulfonate —
    /// where the central atom carries two or more equivalent terminal O/S atoms, or the single
    /// bond to an O⁻ or S⁻ as in a phenolate.
    ///
    /// This is a distinct bond order in AM1-BCC, not a rounding of single and double, and the
    /// distinction is worth a variant: the tabulated correction for a delocalized C–O
    /// (`0.16`–`0.34` depending on the carbon type) differs from both the single-bond value
    /// (`0.03`–`0.17`) and the double-bond one, by up to 0.2 e on the bond.
    Delocalized,
    /// The bond between a nitrogen with two or three neighbours and an O or S that ends there: of a
    /// nitroso compound, a nitrone or an aromatic N-oxide. A nitro group's are [`Self::Delocalized`].
    Conjugated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hybridization {
    Sp3,
    Sp2,
    Sp,
    None,
}

#[derive(Clone, Debug)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
    pub order: BondOrder,
    /// Distance in Ångström.
    pub length: f64,
}

/// A perceived ring, in cyclic order.
#[derive(Clone, Debug)]
pub struct Ring {
    pub atoms: Vec<usize>,
    pub aromatic: bool,
    /// Whether AM1-BCC takes notice of it: up to ten atoms of C, N, O, P and S.
    pub counted: bool,
}

impl Ring {
    pub fn size(&self) -> usize {
        self.atoms.len()
    }
}

#[derive(Clone, Debug)]
pub struct Topology {
    pub bonds: Vec<Bond>,
    /// Neighbour atom indices per atom.
    pub neighbors: Vec<Vec<usize>>,
    pub hybridization: Vec<Hybridization>,
    pub aromatic: Vec<bool>,
    pub in_ring: Vec<bool>,
    /// The perceived rings, smallest first.
    pub rings: Vec<Ring>,
    /// Size of the smallest ring containing each atom, if any.
    pub smallest_ring: Vec<Option<usize>>,
    /// Per bond, whether a Kekulé structure makes it a **double** bond.
    ///
    /// Parallel to [`Self::bonds`]. For a non-aromatic bond this just mirrors
    /// `order == BondOrder::Double`; for an aromatic one it is what the valences give, because
    /// `ATOMTYPE_BCC.DEF` distinguishes an atom with two formal single bonds (`[2sb]`) from one
    /// with a single and a double (`[sb,db]`) and an aromatic ring bond is one or the other, never
    /// both.
    ///
    /// This is what separates pyridine's nitrogen (one formal single, one formal double, hence
    /// type 24) from an aliphatic two-coordinate nitrogen (two singles, type 21). The parameter
    /// file settles which is intended: it carries `17–24` at bond type 7, an aromatic bond between
    /// a type-17 carbon — whose own rule *requires* an aromatic two-connected nitrogen neighbour —
    /// and a type-24 nitrogen. That pair is pyridine and nothing else.
    pub kekule_double: Vec<bool>,
    /// Per bond, whether [`Self::kekule_double`] means something for it: `false` for the aromatic
    /// bonds of a ring system that has another Kekulé structure. Benzene has two, so calling one
    /// particular bond of it "single" says nothing about the molecule.
    ///
    /// AM1-BCC has a bond type for exactly this distinction: 7 is "aromatic single", 8 is
    /// "aromatic double", and 10 is plain "aromatic" — a bond that is aromatic *without* a resolved
    /// single/double character. So this is what selects between them. See [`crate::bcc`].
    pub kekule_resolved: Vec<bool>,
    /// Per bond, 1, 2 or 3: its order in the Lewis structure that the types were read from. In a
    /// carboxylate one of the two equal bonds is the double one.
    pub lewis_order: Vec<u8>,
    /// Whether every bond is resolved: the Kekulé structure is the only one there is.
    pub kekule_unique: bool,
    /// Anything the perception could not do confidently. Empty for a molecule it fully
    /// understands. [`crate::bcc`] adds to this and surfaces it on the result, because a
    /// silently mistyped atom is the failure mode worth preventing.
    pub warnings: Vec<String>,
}

/// Another way to draw a molecule: the whole structure, for each of the equally good choices of
/// one group of bonds.
pub(crate) type Alternatives = Vec<Topology>;

impl Topology {
    /// The bonds, rings and bond orders of a molecule, from its geometry.
    ///
    /// Where the valences allow several structures, the one with the most aromatic rings is taken,
    /// then the one with its negative charge on nitrogen rather than on oxygen or sulfur, and only
    /// then the one that suits the bond lengths best.
    pub fn perceive(molecule: &Molecule) -> Self {
        Self::structures(molecule, None, &|_| 0).0
    }

    /// [`Self::perceive`], and per group of bonds that could as well be drawn otherwise every
    /// structure there is: the two forms of an enolate, or the three of a guanidinium. With the
    /// total `charge`, a structure that does not add up to it is reported. Between structures that
    /// are otherwise alike those with the lowest `cost` are kept.
    pub(crate) fn structures(
        molecule: &Molecule,
        charge: Option<f64>,
        cost: &dyn Fn(&Self) -> usize,
    ) -> (Self, Vec<Alternatives>) {
        let frame = Frame::of(molecule, charge.unwrap_or(molecule.charge));
        let mut warnings = Vec::new();
        let (orders, groups) = frame.orders(charge, cost, &mut warnings);
        let alternatives = groups
            .into_iter()
            .map(|(edges, options)| {
                options
                    .into_iter()
                    .map(|option| {
                        let mut orders = orders.clone();
                        for (&k, x) in edges.iter().zip(option) {
                            orders[k] = x;
                        }
                        frame.with_orders(orders, Vec::new())
                    })
                    .collect()
            })
            .collect();
        (frame.with_orders(orders, warnings), alternatives)
    }

    /// How many neighbours atom `i` has.
    pub fn coordination(&self, i: usize) -> usize {
        self.neighbors[i].len()
    }

    /// The formal bond kinds of bond `k`, as `ATOMTYPE_BCC.DEF` counts them: `(sb, db, tb)`.
    ///
    /// These are the file's **lowercase** kinds, which are the inclusive ones: `sb` is "single
    /// bond, including aromatic single, delocalized bond (9 in AM1-BCC)" and `db` is "double bond,
    /// including aromatic double". An aromatic bond is therefore one *or* the other according to
    /// [`Self::kekule_double`], never both — which is the distinction rules like `[2sb]` versus
    /// `[sb,db]` rest on. A [`BondOrder::Conjugated`] bond is none of them.
    pub fn bond_kinds(&self, k: usize) -> (bool, bool, bool) {
        match self.bonds[k].order {
            BondOrder::Single | BondOrder::Delocalized => (true, false, false),
            BondOrder::Double => (false, true, false),
            BondOrder::Triple => (false, false, true),
            BondOrder::Conjugated => (false, false, false),
            BondOrder::Aromatic => {
                if self.kekule_double[k] {
                    (false, true, false)
                } else {
                    (true, false, false)
                }
            }
        }
    }

    /// Index of the bond joining `i` and `j`, if they are bonded.
    pub fn bond_between(&self, i: usize, j: usize) -> Option<usize> {
        self.bonds
            .iter()
            .position(|b| (b.i == i && b.j == j) || (b.i == j && b.j == i))
    }

    /// How many bonds of atom `i` are of each formal kind: `(sb, db, tb)`.
    pub fn bond_kind_counts(&self, i: usize) -> (usize, usize, usize) {
        let (mut s, mut d, mut t) = (0, 0, 0);
        for (k, b) in self.bonds.iter().enumerate() {
            if b.i != i && b.j != i {
                continue;
            }
            let (sb, db, tb) = self.bond_kinds(k);
            s += usize::from(sb);
            d += usize::from(db);
            t += usize::from(tb);
        }
        (s, d, t)
    }

    /// The smallest ring containing both atoms of a bond, if any.
    pub fn ring_size_of_bond(&self, i: usize, j: usize) -> Option<usize> {
        self.rings
            .iter()
            .filter(|r| r.atoms.contains(&i) && r.atoms.contains(&j))
            .map(|r| r.size())
            .min()
    }
}

/// How the warning begins that the bond orders do not belong to the charge of the molecule.
const OTHER_CHARGE: &str = "the bond orders found are those of a molecule with charge";

/// Rings beyond this size are not looked at by antechamber.
pub(crate) const LARGEST_RING: usize = 10;

/// What the geometry alone says: who is bonded to whom, and the rings.
struct Frame<'a> {
    molecule: &'a Molecule,
    charge: f64,
    neighbors: Vec<Vec<usize>>,
    bonds: Vec<Bond>,
    /// Hydrogens between two atoms as good as each other, with the one it is bonded to first.
    shared: Vec<(usize, usize, usize)>,
    rings: Vec<Vec<usize>>,
    in_ring: Vec<bool>,
    smallest_ring: Vec<Option<usize>>,
    hybridization: Vec<Hybridization>,
}

/// A group of bonds and the orders, less one, that they can have.
type Choice = (Vec<usize>, Vec<Vec<u8>>);

impl<'a> Frame<'a> {
    fn of(molecule: &'a Molecule, charge: f64) -> Self {
        let nat = molecule.atoms.len();
        let mut neighbors = vec![Vec::new(); nat];
        let mut bonds = Vec::new();

        let (pairs, shared) = bonded_pairs(molecule);
        for (i, j, d) in pairs {
            neighbors[i].push(j);
            neighbors[j].push(i);
            bonds.push(Bond {
                i,
                j,
                order: BondOrder::Single, // refined below
                length: d,
            });
        }

        // Rings first: aromaticity needs ring sizes, and the old code could not ask for them
        // because it only tracked a boolean.
        let rings_raw = smallest_rings(nat, &bonds);
        let mut in_ring = vec![false; nat];
        let mut smallest_ring: Vec<Option<usize>> = vec![None; nat];
        for ring in &rings_raw {
            for &a in ring {
                in_ring[a] = true;
                smallest_ring[a] = Some(match smallest_ring[a] {
                    Some(s) => s.min(ring.len()),
                    None => ring.len(),
                });
            }
        }

        let mut hybridization = vec![Hybridization::None; nat];
        for i in 0..nat {
            hybridization[i] = perceive_hybridization(molecule, &neighbors, i);
        }

        Self {
            molecule,
            neighbors,
            bonds,
            shared,
            charge,
            rings: rings_raw,
            in_ring,
            smallest_ring,
            hybridization,
        }
    }

    /// The structure with these orders, less one.
    fn with_orders(&self, orders: Vec<u8>, mut warnings: Vec<String>) -> Topology {
        let (molecule, neighbors) = (self.molecule, &self.neighbors);
        let nat = molecule.atoms.len();
        let mut bonds = self.bonds.clone();
        for (b, &extra) in bonds.iter_mut().zip(&orders) {
            b.order = match extra {
                0 => BondOrder::Single,
                1 => BondOrder::Double,
                _ => BondOrder::Triple,
            };
        }

        // The indole rule, from the definition file's own closing note: "For AM1-BCC, five-
        // memberred ring connected to a six memberred aromatic ring (like indole) is not
        // considerred aromatic." What antechamber asks is whether an atom that is in rings of both
        // sizes is in two aromatic ones.
        let found: Vec<bool> = self
            .rings
            .iter()
            .map(|atoms| self.ring_is_aromatic(&orders, atoms))
            .collect();
        let mut count = vec![0usize; nat];
        for (ring, _) in self.rings.iter().zip(&found).filter(|(_, &f)| f) {
            for &a in ring {
                count[a] += 1;
            }
        }
        let has = |a: usize, size: usize| {
            self.rings
                .iter()
                .any(|r| r.len() == size && r.contains(&a) && self.counts_as_ring(r))
        };
        let mut rings: Vec<Ring> = self
            .rings
            .iter()
            .zip(found)
            .map(|(atoms, aromatic)| Ring {
                atoms: atoms.clone(),
                counted: self.counts_as_ring(atoms),
                aromatic: aromatic
                    && !(atoms.len() == 5 && atoms.iter().any(|&a| count[a] >= 2 && has(a, 6))),
            })
            .collect();

        // An atom is aromatic if it survives in some aromatic ring.
        let mut aromatic = vec![false; nat];
        for ring in rings.iter().filter(|r| r.aromatic) {
            for &a in &ring.atoms {
                aromatic[a] = true;
            }
        }

        // A bond is aromatic in a ring of five or six whose atoms all are, by this ring or by
        // others: fluoranthene's five-membered ring has two such bonds. In biphenyl the bond
        // joining the two rings connects two aromatic atoms but is itself an ordinary single bond.
        for ring in &mut rings {
            if !matches!(ring.size(), 5 | 6)
                || !self.counts_as_ring(&ring.atoms)
                || !ring.atoms.iter().all(|&a| aromatic[a])
            {
                continue;
            }
            for (b, &extra) in bonds.iter_mut().zip(&orders) {
                if extra < 2 && ring.atoms.contains(&b.i) && ring.atoms.contains(&b.j) {
                    b.order = BondOrder::Aromatic;
                }
            }
        }

        // Delocalized groups: carboxylate, nitro, phosphate, sulfonate, N-oxide.
        mark_delocalized(molecule, neighbors, &orders, &mut bonds);

        // The orders are those of a Kekulé structure, so `sb` and `db` are defined on an aromatic
        // bond too. Where the ring has another one, neither is more than a label.
        let kekule_double: Vec<bool> = bonds
            .iter()
            .enumerate()
            .map(|(k, b)| match b.order {
                BondOrder::Aromatic => orders[k] == 1,
                order => order == BondOrder::Double,
            })
            .collect();
        let lewis_order = lewis_orders(molecule, self.charge, neighbors, &orders, &bonds);
        // If they are drawn as a chemist would and it adds up, there is nothing wrong. Unless that took
        // more bonds: then the types, and the corrections with them, are those of the dianion.
        let (low, high) = drawn_charge(molecule, neighbors, &bonds, &lewis_order);
        let count = |orders: &[u8]| orders.iter().map(|x| usize::from(*x)).sum::<usize>();
        let joined = count(&lewis_order) > count(&orders) + orders.len();
        if !joined && (low..=high).contains(&(self.charge.round() as i32)) {
            warnings.retain(|w| !w.starts_with(OTHER_CHARGE));
        }
        let kekule_resolved = resolved_bonds(nat, &bonds, &kekule_double);
        let kekule_unique = kekule_resolved.iter().all(|&r| r);

        for &(h, a, b) in &self.shared {
            warnings.push(format!(
                "atom {h} (H) is shared almost equally between atoms {a} and {b}; it is taken to \
                 be bonded to {a}, and the charges depend on that"
            ));
        }
        // Report what could not be typed, rather than letting it fall through silently.
        for (i, atom) in molecule.atoms.iter().enumerate() {
            if !matches!(atom.z, 1 | 6 | 7 | 8 | 9 | 14 | 15 | 16 | 17 | 35 | 53) {
                warnings.push(format!(
                    "atom {i} ({}) has no AM1-BCC atom type; its charge will be the raw AM1 \
                     Mulliken value and every bond to it is left uncorrected",
                    z_to_symbol(atom.z).unwrap_or("?")
                ));
            } else if matches!(atom.z, 15 | 16) && neighbors[i].len() > 4 {
                warnings.push(format!(
                    "atom {i} ({}) has {} neighbors, more than any AM1-BCC atom type of its \
                     element; the corrections of its bonds are not to be relied on",
                    z_to_symbol(atom.z).unwrap_or("?"),
                    neighbors[i].len()
                ));
            }
        }

        Topology {
            bonds,
            neighbors: self.neighbors.clone(),
            hybridization: self.hybridization.clone(),
            aromatic,
            in_ring: self.in_ring.clone(),
            rings,
            smallest_ring: self.smallest_ring.clone(),
            kekule_double,
            kekule_resolved,
            lewis_order,
            kekule_unique,
            warnings,
        }
    }

    /// Whether antechamber sees this ring: up to ten atoms, none of them a silicon, a boron or a
    /// carbon with a triple bond.
    fn counts_as_ring(&self, ring: &[usize]) -> bool {
        ring.len() <= LARGEST_RING
            && ring.iter().all(|&a| match self.molecule.atoms[a].z {
                6 => self.neighbors[a].len() > 2,
                7 | 8 | 15 | 16 => true,
                _ => false,
            })
    }

    /// Whether a ring is what `ATOMTYPE_BCC.DEF` calls AR1 or AR2, the two classes that every rule
    /// asking for an aromatic atom accepts.
    ///
    /// This is antechamber's test and not Hückel's: a ring of atoms that all have a p orbital to
    /// give, two of them at most being an O or S, and no double bond to an atom outside of any
    /// ring. Azulene passes it, a quinone and uracil do not (AR3), nor does anything with an sp3
    /// atom (AR4, AR5).
    fn ring_is_aromatic(&self, orders: &[u8], ring: &[usize]) -> bool {
        if !self.counts_as_ring(ring) {
            return false;
        }
        let mut total = 0;
        for &a in ring {
            total += match (self.molecule.atoms[a].z, self.neighbors[a].len()) {
                (6, 3) | (7, ..=3) | (15, 2) => 2,
                (8 | 16, 2) | (15, 3) => 1,
                (6 | 15 | 16, _) => return false,
                _ => 0,
            };
        }
        let outside = |a: usize| {
            !self
                .rings
                .iter()
                .any(|r| r.contains(&a) && self.counts_as_ring(r))
        };
        let quinone = self.bonds.iter().zip(orders).any(|(b, &extra)| {
            extra == 1
                && ((ring.contains(&b.i) && outside(b.j)) || (ring.contains(&b.j) && outside(b.i)))
        });
        total >= ring.len() + 3 && !quinone
    }

    /// The order of every bond, less one, and what else it could be. See [`Topology::perceive`].
    fn orders(
        &self,
        charge: Option<f64>,
        cost: &dyn Fn(&Topology) -> usize,
        warnings: &mut Vec<String>,
    ) -> (Vec<u8>, Vec<Choice>) {
        use crate::bond_orders::{assign, valences, Edge, Surroundings, Valence, UNUSUAL};
        let (molecule, neighbors) = (self.molecule, &self.neighbors);
        let z = |a: usize| molecule.atoms[a].z;
        let allowed: Vec<Vec<Valence>> = (0..neighbors.len())
            .map(|a| {
                let ends = |n: &&usize| neighbors[**n].len() == 1 && matches!(z(**n), 6 | 7);
                let nitrogen = match neighbors[a][..] {
                    [n] if z(n) == 7 => Some(n),
                    _ => None,
                };
                let around = Surroundings {
                    neighbours: neighbors[a].len(),
                    terminal_chalcogens: terminal_chalcogens(molecule, neighbors, a),
                    terminal_carbon_or_nitrogen: neighbors[a].iter().filter(ends).count(),
                    beside_two_coordinate_nitrogen: nitrogen
                        .is_some_and(|n| neighbors[n].len() == 2),
                    beside_n_oxide_nitrogen: nitrogen.is_some_and(|n| {
                        neighbors[n].len() == 3 && terminal_chalcogens(molecule, neighbors, n) == 1
                    }),
                };
                valences(z(a), around)
            })
            .collect();
        let edges: Vec<Edge> = self
            .bonds
            .iter()
            .map(|b| {
                let lengths = reference_lengths(z(b.i), z(b.j));
                // In units of 10⁻⁵ Å; without a reference any order fits equally well.
                let misfit = lengths.map_or([0; 3], |r| {
                    r.map(|r| ((b.length - r).abs() * 1.0e5).round() as u32)
                });
                Edge {
                    a: b.i,
                    b: b.j,
                    misfit,
                }
            })
            .collect();
        let Some(found) = assign(neighbors.len(), &edges, &allowed) else {
            warnings.push(
                "no assignment of bond orders gives every atom a valence it can have; all bonds \
                 are treated as single"
                    .to_string(),
            );
            return (vec![0; edges.len()], Vec::new());
        };
        if found.truncated {
            warnings.push(
                "the molecule is too interconnected for an exhaustive search of its bond orders; \
                 the ones used may not be the best"
                    .to_string(),
            );
        }

        let mut incident = vec![Vec::new(); neighbors.len()];
        for (k, e) in edges.iter().enumerate() {
            incident[e.a].push(k);
            incident[e.b].push(k);
        }
        let valence = |orders: &[u8], a: usize| -> Option<Valence> {
            let used: u8 = incident[a].iter().map(|&k| orders[k]).sum();
            allowed[a].iter().find(|v| v.extra == used).copied()
        };
        let mut orders = found.extra;
        let mut groups = Vec::new();
        for group in found.groups {
            let mut atoms: Vec<usize> = group
                .edges
                .iter()
                .flat_map(|&k| [edges[k].a, edges[k].b])
                .collect();
            atoms.sort_unstable();
            atoms.dedup();
            let rings: Vec<&Vec<usize>> = self
                .rings
                .iter()
                .filter(|r| r.iter().any(|a| atoms.binary_search(a).is_ok()))
                .collect();
            let with = |option: &[u8]| {
                let mut trial = orders.clone();
                for (&k, &x) in group.edges.iter().zip(option) {
                    trial[k] = x;
                }
                trial
            };
            // Fewer aromatic rings lost.
            let rank = |option: &[u8]| -> usize {
                let trial = with(option);
                let aromatic = rings.iter().filter(|r| self.ring_is_aromatic(&trial, r));
                rings.len() - aromatic.count()
            };
            let ranks: Vec<usize> = group.options.iter().map(|o| rank(o)).collect();
            let Some(&best) = ranks.iter().min() else {
                continue;
            };
            let mut kept: Vec<Vec<u8>> = group
                .options
                .into_iter()
                .zip(ranks)
                .filter(|(_, r)| *r == best)
                .map(|(o, _)| o)
                .collect();
            if kept.len() > 1 {
                let costs: Vec<usize> = kept
                    .iter()
                    .map(|o| cost(&self.with_orders(with(o), Vec::new())))
                    .collect();
                let least = costs.iter().min().copied();
                let mut costs = costs.into_iter();
                kept.retain(|_| costs.next() == least);
            }
            let misfit = |o: &[u8]| -> u32 {
                let of = |(&k, &x): (&usize, &u8)| edges[k].misfit[usize::from(x)];
                group.edges.iter().zip(o).map(of).sum()
            };
            if let Some(chosen) = kept.iter().min_by_key(|o| misfit(o)) {
                orders = with(chosen);
            }
            if kept.len() > 1 {
                groups.push((group.edges, kept));
            }
        }

        for a in 0..neighbors.len() {
            if valence(&orders, a).is_some_and(|v| v.penalty >= UNUSUAL) {
                warnings.push(format!(
                    "atom {a} ({}) has a valence in every structure tried that AM1-BCC has no \
                     atom type for: a radical, an unusual ion or a distorted geometry",
                    z_to_symbol(z(a)).unwrap_or("?")
                ));
            }
        }
        let known = |a: usize| matches!(z(a), 1 | 5..=9 | 14..=17 | 35 | 53);
        if let Some(charge) = charge.filter(|_| (0..neighbors.len()).all(known)) {
            let drawn: i32 = (0..neighbors.len())
                .filter_map(|a| valence(&orders, a))
                .map(|v| i32::from(v.charge))
                .sum();
            if (f64::from(drawn) - charge).abs() > 0.5 {
                warnings.push(format!(
                    "{OTHER_CHARGE} {drawn:+}, not \
                     {charge:+}; the atom types may not be the ones you expect"
                ));
            }
        }
        (orders, groups)
    }
}

/// The smallest ring through each bond, deduplicated.
///
/// Not the union-find spanning tree the previous version used. That built one arbitrary spanning
/// forest and took the fundamental cycle of each remaining edge, which in a fused system returns
/// whichever large cycle the tree happened to produce — for naphthalene it can hand back the
/// 10-membered perimeter instead of the two 6-rings. Aromaticity is decided by ring *size*, so a
/// 10-ring where a 6-ring belongs is not a cosmetic difference.
///
/// Here, for every bond, the shortest path between its endpoints that does not use the bond
/// itself is found by breadth-first search; that path plus the bond is the smallest ring through
/// it. The union over bonds contains every ring that any bond is the smallest member of, which is
/// what ring perception is for. It is not a formal SSSR basis — it can return more rings than
/// `E − V + 1` — but it never returns a large ring in place of a small one, which is the failure
/// that mattered.
fn smallest_rings(nat: usize, bonds: &[Bond]) -> Vec<Vec<usize>> {
    let mut adjacency = vec![Vec::new(); nat];
    for b in bonds {
        adjacency[b.i].push(b.j);
        adjacency[b.j].push(b.i);
    }

    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();

    for b in bonds {
        if let Some(path) = shortest_path_avoiding_edge(&adjacency, b.i, b.j) {
            // `path` runs from j back to i; with the bond itself it closes the ring.
            if path.len() < 3 || path.len() > 12 {
                continue;
            }
            let mut key = path.clone();
            key.sort_unstable();
            if seen.insert(key) {
                found.push(path);
            }
        }
    }
    found.sort_by_key(|r| r.len());
    found
}

/// Shortest path from `from` to `to` that does not traverse the direct `from`–`to` edge.
fn shortest_path_avoiding_edge(
    adjacency: &[Vec<usize>],
    from: usize,
    to: usize,
) -> Option<Vec<usize>> {
    use std::collections::VecDeque;
    let n = adjacency.len();
    let mut prev = vec![usize::MAX; n];
    let mut seen = vec![false; n];
    let mut queue = VecDeque::new();
    seen[from] = true;
    queue.push_back(from);

    while let Some(x) = queue.pop_front() {
        for &y in &adjacency[x] {
            // Skip the direct edge, in both directions, but only as the very first step.
            if x == from && y == to {
                continue;
            }
            if y == to {
                let mut path = vec![to, x];
                let mut c = x;
                while c != from {
                    c = prev[c];
                    path.push(c);
                }
                return Some(path);
            }
            if !seen[y] {
                seen[y] = true;
                prev[y] = x;
                queue.push_back(y);
            }
        }
    }
    None
}

/// The bonded pairs with their lengths in ångström: closer than their covalent radii allow for a
/// stretched bond, and no more of them than an atom can have. Also the hydrogens that could as well
/// have been given to another atom.
#[allow(clippy::type_complexity)]
fn bonded_pairs(molecule: &Molecule) -> (Vec<(usize, usize, f64)>, Vec<(usize, usize, usize)>) {
    /// How much longer than the sum of the covalent radii a bond may be. A factor on the sum
    /// instead lets the heavy atoms reach across a ring, or from one iodine of CH₂I₂ to the other.
    const STRETCH: f64 = 0.40;
    /// Two bonds of a hydrogen this close in length, Å, are as good as each other.
    const EQUAL: f64 = 0.02;
    let radius = |a: usize| covalent_radius_angstrom(molecule.atoms[a].z);
    let nat = molecule.atoms.len();
    let mut pairs = Vec::new();
    for i in 0..nat {
        for j in (i + 1)..nat {
            let d =
                (molecule.atoms[j].position - molecule.atoms[i].position).norm() * BOHR_TO_ANGSTROM;
            if d > 0.4 && d < radius(i) + radius(j) + STRETCH {
                pairs.push((i, j, d));
            }
        }
    }
    // The bridgeheads of bicyclo[1.1.1]pentane are 1.85 Å apart and not bonded: they have their
    // four bonds already. The most stretched bond of a crowded atom goes first.
    let most = |z: u8| match z {
        1 | 9 => 1,
        8 => 3,
        5..=7 => 4,
        _ => usize::MAX,
    };
    let mut count = vec![0usize; nat];
    for &(i, j, _) in &pairs {
        count[i] += 1;
        count[j] += 1;
    }
    let crowded = |a: usize, count: &[usize]| count[a] > most(molecule.atoms[a].z);
    let excess = |p: &(usize, usize, f64)| p.2 - radius(p.0) - radius(p.1);
    let mut shared = Vec::new();
    while let Some(k) = (0..pairs.len())
        .filter(|&k| crowded(pairs[k].0, &count) || crowded(pairs[k].1, &count))
        .max_by(|&x, &y| excess(&pairs[x]).total_cmp(&excess(&pairs[y])))
    {
        let gone = pairs.remove(k);
        for (h, other) in [(gone.0, gone.1), (gone.1, gone.0)] {
            if molecule.atoms[h].z == 1 && count[h] == 2 {
                let kept = pairs.iter().find(|p| p.0 == h || p.1 == h);
                if let Some(p) = kept.filter(|p| excess(&gone) - excess(p) < EQUAL) {
                    shared.push((h, p.0 + p.1 - h, other));
                }
            }
        }
        count[gone.0] -= 1;
        count[gone.1] -= 1;
    }
    (pairs, shared)
}

/// Neighbours of `atom` that are O or S with no other neighbour.
fn terminal_chalcogens(molecule: &Molecule, neighbors: &[Vec<usize>], atom: usize) -> usize {
    neighbors[atom]
        .iter()
        .filter(|&&n| matches!(molecule.atoms[n].z, 8 | 16) && neighbors[n].len() == 1)
        .count()
}

/// Mark the bonds of delocalized groups, as antechamber's `bondtype` does.
///
/// Between a central atom and an O or S that ends there, a bond is delocalized
///
/// * at a carbon, nitrogen or phosphorus with two or more of them (carboxylate, nitro, phosphate),
///   and at a sulfur with two if it has three neighbours (sulfinate) or with three if it has four
///   (sulfonate, sulfate). The two of a **sulfone or a sulfonamide are plain double bonds**, as
///   are those of carbon dioxide.
/// * wherever it is a single bond: the O⁻ of a phenolate, an enolate or an amine oxide.
///
/// At a nitrogen with two or three neighbours the bond is of a kind of its own unless it is one of
/// the two double bonds of a nitro group. There antechamber's answer depends on whether the oxygen
/// or the nitrogen comes first in the file. The one it gives when the oxygen does is taken here:
/// with it the dipole moments of pyridine N-oxide, a nitrone and two nitroso compounds are within
/// 0.25 D of the HF/6-31G* ones the corrections were made to reproduce, and with the other up to
/// 1.7 D off.
fn mark_delocalized(
    molecule: &Molecule,
    neighbors: &[Vec<usize>],
    orders: &[u8],
    bonds: &mut [Bond],
) {
    let group: Vec<bool> = (0..molecule.atoms.len())
        .map(|centre| {
            let terminal = terminal_chalcogens(molecule, neighbors, centre);
            match (molecule.atoms[centre].z, neighbors[centre].len()) {
                (6 | 7, 3) | (15, 4) => terminal >= 2,
                (16, 3) => terminal == 2,
                (16, 4) => terminal >= 3,
                _ => false,
            }
        })
        .collect();
    let ends = |a: usize| matches!(molecule.atoms[a].z, 8 | 16) && neighbors[a].len() == 1;
    let oxide = |a: usize| molecule.atoms[a].z == 7 && neighbors[a].len() < 4;
    for (b, &extra) in bonds.iter_mut().zip(orders) {
        let nitro = |a: usize| group[a] && extra == 1;
        if (ends(b.i) && oxide(b.j) && !nitro(b.j)) || (ends(b.j) && oxide(b.i) && !nitro(b.i)) {
            b.order = BondOrder::Conjugated;
        } else if (ends(b.i) && (extra == 0 || group[b.j]))
            || (ends(b.j) && (extra == 0 || group[b.i]))
        {
            b.order = BondOrder::Delocalized;
        }
    }
}

/// The bond orders as a chemist would write them. Those the types are read from make every bond of a
/// carboxylate, nitro, phosphate or sulfonate group a double one; here the longest of them are
/// single until the central atom has the valence it is drawn with. Antechamber's sulfur dioxide
/// is the dianion O⁻-S-O⁻, its N-sulfinylaniline likewise: these are O=S=O and N=S=O here. The
/// formal charges add up to `charge` wherever one of the changes below brings that about.
fn lewis_orders(
    molecule: &Molecule,
    charge: f64,
    neighbors: &[Vec<usize>],
    orders: &[u8],
    bonds: &[Bond],
) -> Vec<u8> {
    let mut out: Vec<u8> = orders.iter().map(|x| x + 1).collect();
    for (centre, near) in neighbors.iter().enumerate() {
        let most = match (molecule.atoms[centre].z, near.len()) {
            (6 | 7, 3) | (15, 4) | (16, 3) => 1,
            (16, 4) => 2,
            _ => continue,
        };
        let mut double: Vec<usize> = (0..bonds.len())
            .filter(|&k| (bonds[k].i == centre || bonds[k].j == centre) && orders[k] == 1)
            .collect();
        let surplus = double.len().saturating_sub(most);
        double.retain(|&k| {
            let other = bonds[k].i + bonds[k].j - centre;
            matches!(molecule.atoms[other].z, 8 | 16) && neighbors[other].len() == 1
        });
        double.sort_by(|&x, &y| bonds[y].length.total_cmp(&bonds[x].length));
        for k in double.into_iter().take(surplus) {
            out[k] = 1;
        }
    }
    // What the types leave open is settled by the charge of the molecule: a sulfite ion or sulfur
    // trioxide, a pyrrolide drawn with a nitrogen that has two double bonds, ozone.
    let target = charge.round() as i32;
    let drawn = |out: &[u8]| drawn_charge(molecule, neighbors, bonds, out);
    let mut left = 2 * neighbors.len();
    while left > 0 {
        left -= 1;
        let (low, high) = drawn(&out);
        let next = if high < target {
            joined(molecule, neighbors, bonds, &out)
        } else if low > target {
            parted(molecule, neighbors, bonds, &out)
        } else {
            break;
        };
        match next {
            Some(next) => out = next,
            None => break,
        }
    }
    out
}

/// The sum of the formal charges in a structure with these bond orders. A carbon with three bonds
/// may be the anion or the cation, so that there is a least and a greatest one.
fn drawn_charge(
    molecule: &Molecule,
    neighbors: &[Vec<usize>],
    bonds: &[Bond],
    orders: &[u8],
) -> (i32, i32) {
    let mut sum = vec![0i32; neighbors.len()];
    for (b, &order) in bonds.iter().zip(orders) {
        sum[b.i] += i32::from(order);
        sum[b.j] += i32::from(order);
    }
    let of = |a: usize| -> (i32, i32) {
        let n = sum[a];
        let one = |q| (q, q);
        match (molecule.atoms[a].z, neighbors[a].len()) {
            (1, _) => one(n - 1),
            (5, 4) => one(-1),
            (6, _) if n == 3 => (-1, 1),
            (7, _) => one(n - 3),
            (8, _) => one(n - 2),
            // Up to six bonds; an odd one short of that is an anion's, or a cation's.
            (15, _) => one([0, -2, -1, 0, 1, 0, -1][n.clamp(0, 6) as usize]),
            (16, _) => match n {
                0 => one(-2),
                1 => one(-1),
                3 => one(1),
                5 => (-1, 1),
                _ => one(0),
            },
            (9 | 17 | 35 | 53, _) if n == 0 => one(-1),
            _ => one(0),
        }
    };
    let all = (0..neighbors.len()).map(of);
    all.fold((0, 0), |s, q| (s.0 + q.0, s.1 + q.1))
}

/// A structure whose charge is two higher: a bond between two atoms that are short of one, or two
/// from the atom between them.
fn joined(
    molecule: &Molecule,
    neighbors: &[Vec<usize>],
    bonds: &[Bond],
    orders: &[u8],
) -> Option<Vec<u8>> {
    let around = |a: usize| (0..bonds.len()).filter(move |&k| bonds[k].i == a || bonds[k].j == a);
    let z = |a: usize| molecule.atoms[a].z;
    let lacking = |centre: usize| -> Vec<usize> {
        let is = |k: &usize| {
            let other = bonds[*k].i + bonds[*k].j - centre;
            matches!((z(other), neighbors[other].len()), (8 | 16, 1) | (7, 2))
                && around(other).all(|k| orders[k] == 1)
        };
        around(centre).filter(is).collect()
    };
    let single = |a: usize| around(a).all(|k| orders[k] == 1);
    let mut best: Option<(f64, Vec<usize>)> = None;
    for centre in 0..neighbors.len() {
        let ends = lacking(centre);
        let (rank, bonds) = match (z(centre), neighbors[centre].len(), ends.len()) {
            // Sulfur trioxide is flat, the sulfite ion is not.
            (16, 3, 2) => (angle_sum(molecule, neighbors, centre), ends),
            (16, 2, 2) if single(centre) => (0.0, ends),
            // Ozone O=O⁺-O⁻ and the nitronium ion.
            (8, 2, 2) if single(centre) => (0.0, vec![ends[0]]),
            (7, 2, 1) if around(centre).map(|k| orders[k]).sum::<u8>() == 3 => (0.0, ends),
            _ => continue,
        };
        if best.as_ref().is_none_or(|b| rank > b.0) {
            best = Some((rank, bonds));
        }
    }
    let mut out = orders.to_vec();
    best?.1.into_iter().for_each(|k| out[k] = 2);
    Some(out)
}

/// A structure whose charge is two lower: P⁺=O as P-O⁻, or the nitrogen of an azolate ion with its
/// two double bonds moved around the ring.
fn parted(
    molecule: &Molecule,
    neighbors: &[Vec<usize>],
    bonds: &[Bond],
    orders: &[u8],
) -> Option<Vec<u8>> {
    let mut out = orders.to_vec();
    let around = |a: usize| (0..bonds.len()).filter(move |&k| bonds[k].i == a || bonds[k].j == a);
    let z = |a: usize| molecule.atoms[a].z;
    for (centre, near) in neighbors.iter().enumerate() {
        let double: Vec<usize> = around(centre).filter(|&k| orders[k] == 2).collect();
        let far = |k: usize| bonds[k].i + bonds[k].j - centre;
        if z(centre) == 15 && near.len() == 3 && double.len() == 1 {
            let end = far(double[0]);
            if matches!(z(end), 8 | 16) && neighbors[end].len() == 1 {
                out[double[0]] = 1;
                return Some(out);
            }
        }
        if z(centre) == 7 && near.len() == 2 && double.len() == 2 {
            // Single and double bonds in turn from one neighbour to the other.
            let mut path = Vec::new();
            let mut seen = vec![false; neighbors.len()];
            seen[centre] = true;
            seen[far(double[0])] = true;
            let ends = (far(double[0]), far(double[1]));
            if alternating(bonds, orders, ends, 1, &mut seen, &mut path) {
                double.iter().for_each(|&k| out[k] = 1);
                path.iter().for_each(|&k| out[k] = 3 - orders[k]);
                return Some(out);
            }
        }
    }
    None
}

/// Walk from one atom to the other over bonds of order 1, 2, 1, ... and end with a single one.
fn alternating(
    bonds: &[Bond],
    orders: &[u8],
    (at, end): (usize, usize),
    order: u8,
    seen: &mut [bool],
    path: &mut Vec<usize>,
) -> bool {
    if path.len() > LARGEST_RING {
        return false;
    }
    for (k, b) in bonds.iter().enumerate() {
        if orders[k] != order || (b.i != at && b.j != at) {
            continue;
        }
        let next = b.i + b.j - at;
        if seen[next] {
            continue;
        }
        path.push(k);
        if next == end && order == 1 {
            return true;
        }
        seen[next] = true;
        if alternating(bonds, orders, (next, end), 3 - order, seen, path) {
            return true;
        }
        seen[next] = false;
        path.pop();
    }
    false
}

/// Per bond, whether its place in the Kekulé structure `double` is the only one it could have.
///
/// Each system of aromatic bonds is looked at on its own: every atom with a double bond in it needs
/// exactly one, and if the atoms can be paired up another way the labels in that system are
/// arbitrary.
fn resolved_bonds(nat: usize, bonds: &[Bond], double: &[bool]) -> Vec<bool> {
    use crate::bond_orders::{assign, Edge, Valence};
    let aromatic: Vec<usize> = (0..bonds.len())
        .filter(|&k| bonds[k].order == BondOrder::Aromatic)
        .collect();
    let mut group = (0..nat).collect::<Vec<_>>();
    fn root(group: &mut [usize], mut a: usize) -> usize {
        while group[a] != a {
            group[a] = group[group[a]];
            a = group[a];
        }
        a
    }
    for &k in &aromatic {
        let (a, b) = (root(&mut group, bonds[k].i), root(&mut group, bonds[k].j));
        group[a] = b;
    }
    let mut resolved = vec![true; bonds.len()];
    let mut systems: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for &k in &aromatic {
        systems
            .entry(root(&mut group, bonds[k].i))
            .or_default()
            .push(k);
    }
    for system in systems.values() {
        // Compact indices, so that the work is that of the system and not of the molecule.
        let mut atoms: Vec<usize> = system
            .iter()
            .flat_map(|&k| [bonds[k].i, bonds[k].j])
            .collect();
        atoms.sort_unstable();
        atoms.dedup();
        let index = |a: usize| atoms.binary_search(&a).unwrap_or(0);
        let mut needs = vec![0u8; atoms.len()];
        for &k in system {
            if double[k] {
                needs[index(bonds[k].i)] = 1;
                needs[index(bonds[k].j)] = 1;
            }
        }
        let allowed: Vec<Vec<Valence>> = needs
            .iter()
            .map(|&extra| {
                vec![Valence {
                    extra,
                    penalty: 0,
                    charge: 0,
                }]
            })
            .collect();
        let edges = |without: usize| -> Vec<Edge> {
            system
                .iter()
                .filter(|&&k| k != without)
                .map(|&k| Edge {
                    a: index(bonds[k].i),
                    b: index(bonds[k].j),
                    misfit: [0; 3],
                })
                .collect()
        };
        let another = system
            .iter()
            .filter(|&&k| double[k])
            .any(|&k| assign(atoms.len(), &edges(k), &allowed).is_some());
        if another {
            for &k in system {
                resolved[k] = false;
            }
        }
    }
    resolved
}

/// Reference bond lengths (Å) per element pair, `[single, double, triple]`. They decide between
/// orders that suit the valences equally well.
fn reference_lengths(zi: u8, zj: u8) -> Option<[f64; 3]> {
    let key = (zi.min(zj), zi.max(zj));
    Some(match key {
        (6, 6) => [1.54, 1.34, 1.20],
        (6, 7) => [1.47, 1.28, 1.16],
        (6, 8) => [1.43, 1.21, 1.13],
        (7, 7) => [1.45, 1.25, 1.10],
        (7, 8) => [1.40, 1.21, 1.06],
        (8, 8) => [1.48, 1.21, 1.21],
        (6, 15) => [1.84, 1.66, 1.54],
        (6, 16) => [1.82, 1.60, 1.53],
        (7, 15) => [1.77, 1.58, 1.48],
        (7, 16) => [1.71, 1.54, 1.44],
        (8, 15) => [1.63, 1.48, 1.48],
        (8, 16) => [1.57, 1.44, 1.44],
        (15, 15) => [2.21, 2.02, 1.89],
        (15, 16) => [2.10, 1.92, 1.92],
        (16, 16) => [2.05, 1.88, 1.88],
        // Silicon and the halogens form single bonds in everything this is used for.
        _ => return None,
    })
}

fn perceive_hybridization(
    molecule: &Molecule,
    neighbors: &[Vec<usize>],
    i: usize,
) -> Hybridization {
    let z = molecule.atoms[i].z;
    let cn = neighbors[i].len();
    match z {
        1 => Hybridization::None, // H
        6 => match cn {
            4 => Hybridization::Sp3,
            3 => Hybridization::Sp2,
            2 => Hybridization::Sp,
            _ => Hybridization::Sp3,
        },
        7 => match cn {
            4 | 3 => {
                // sp2 if planar/aromatic-like: use average angle proxy.
                if is_planar(molecule, neighbors, i) {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            2 => Hybridization::Sp2,
            1 => Hybridization::Sp,
            _ => Hybridization::Sp3,
        },
        8 => match cn {
            2 => Hybridization::Sp3,
            1 => Hybridization::Sp2,
            _ => Hybridization::Sp3,
        },
        // Divalent sulfur in a ring is a thiophene-type π donor, which the previous version
        // could never express: it returned Sp3 unconditionally, so the `16` in its aromaticity
        // test was unreachable and thiophene's sulfur was never aromatic.
        16 => match cn {
            1 => Hybridization::Sp2,
            2 => {
                if is_planar(molecule, neighbors, i) {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            _ => Hybridization::Sp3,
        },
        _ => Hybridization::Sp3,
    }
}

fn is_planar(molecule: &Molecule, neighbors: &[Vec<usize>], i: usize) -> bool {
    neighbors[i].len() >= 3 && angle_sum(molecule, neighbors, i) > 350.0_f64.to_radians()
}

/// The sum of the three largest angles at an atom, in radians: a full turn if it is planar.
fn angle_sum(molecule: &Molecule, neighbors: &[Vec<usize>], i: usize) -> f64 {
    let nb = &neighbors[i];
    let p0 = molecule.atoms[i].position;
    let mut angles = Vec::new();
    for a in 0..nb.len() {
        for b in (a + 1)..nb.len() {
            let va = (molecule.atoms[nb[a]].position - p0).normalized();
            let vb = (molecule.atoms[nb[b]].position - p0).normalized();
            angles.push(va.dot(vb).clamp(-1.0, 1.0).acos());
        }
    }
    // `total_cmp`, not `partial_cmp(..).unwrap()`: a NaN angle would panic there, and a
    // comparator that panics is the worst failure mode available — it aborts a calculation from
    // inside a sort. `acos` of a clamped dot cannot be NaN today, which is exactly why the
    // `unwrap` survived; this makes the guarantee the code's rather than the caller's.
    angles.sort_by(|a, b| b.total_cmp(a));
    angles.iter().take(3).sum()
}
