// SPDX-License-Identifier: GPL-3.0-or-later

//! Bond orders from valences.
//!
//! A bond length says little on its own: an amide C–N, a sulfone S–C and the C–C between two
//! double bonds all lie nearer to a double bond than to a single one at an AM1 geometry. What
//! settles their orders is that every atom has a valence to fill. So the orders are chosen for
//! the whole molecule at once: every atom gets one of its possible valences, an unusual one at a
//! penalty, and the assignments with the smallest total penalty are kept.
//!
//! This is the idea of antechamber's `bondtype` (Wang, Wang, Kollman & Case, *J. Mol. Graph.
//! Model.* **25**, 247 (2006)), with an exact search in place of its heuristic one.
//!
//! Often there are several: the Kekulé structures of a ring, the two ways to draw an enolate. They
//! are all returned, sorted into the groups of bonds that vary together, and what to make of them
//! is up to [`crate::topology`]. Nothing here depends on the order in which a hash map is read.

use std::collections::BTreeMap;

/// Penalty that no assignment avoids by itself.
const FORBIDDEN: u32 = u32::MAX;

/// Beyond this many partial assignments the search keeps the best ones only.
const MAX_STATES: usize = 100_000;

/// Equally good assignments listed for one group of bonds.
const MAX_OPTIONS: usize = 1024;

/// One way an atom may use the bonds it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Valence {
    /// By how much the sum of its bond orders exceeds its number of neighbours.
    pub extra: u8,
    pub penalty: u32,
    /// The formal charge it has then.
    pub charge: i8,
}

/// What an atom's neighbourhood says about its valences.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Surroundings {
    pub neighbours: usize,
    /// Neighbouring O or S with no other neighbour.
    pub terminal_chalcogens: usize,
    /// Neighbouring C or N with no other neighbour.
    pub terminal_carbon_or_nitrogen: usize,
    /// Of an atom with one neighbour: whether that is a nitrogen with one more.
    pub beside_two_coordinate_nitrogen: bool,
    /// Of an atom with one neighbour: whether that is the nitrogen of an N-oxide, with two more
    /// and no other O or S at the end.
    pub beside_n_oxide_nitrogen: bool,
}

/// What a valence that antechamber does not consider costs: more than any it does.
pub(crate) const UNUSUAL: u32 = 32;

/// The valences of an atom, the usual one first.
///
/// The penalties below [`UNUSUAL`] are those of antechamber's `APS.DAT`. Where that has none
/// antechamber gives up; the ones here only keep the search going. The nitrogen at the end of an
/// azide has no second valence although the file gives it one, since the program never tries it:
/// an azide is drawn N⁻-N≡N.
pub(crate) fn valences(z: u8, around: Surroundings) -> Vec<Valence> {
    let chalcogens = around.terminal_chalcogens;
    let v = |list: &[(u8, u32, i8)]| -> Vec<Valence> {
        list.iter()
            .map(|&(extra, penalty, charge)| Valence {
                extra,
                penalty,
                charge,
            })
            .collect()
    };
    match (column_of(z), around.neighbours) {
        (Column::Halogen, 0) => v(&[(0, 0, -1)]),
        (_, 0) => v(&[(0, 0, 0)]),
        (Column::Carbon, 1) if around.beside_two_coordinate_nitrogen => {
            v(&[(2, 0, -1), (1, 32, 0), (3, FORBIDDEN, 0)])
        }
        // Carbon that is short of a bond is an ion or a radical: the last thing to assume.
        (Column::Carbon, 1) => v(&[(2, 1, -1), (1, 32, 0), (3, FORBIDDEN, 0)]),
        (Column::Carbon, 2) => v(&[(2, 0, 0), (1, 32, -1), (0, 64, 0)]),
        // Two double bonds, so that both are found to be of the delocalized kind.
        (Column::Carbon, 3) if chalcogens >= 2 => v(&[(2, 0, -1), (1, 32, 0), (0, 64, -1)]),
        (Column::Carbon, 3) => v(&[(1, 0, 0), (0, 32, -1)]),
        (Column::Nitrogen, 1) if around.beside_two_coordinate_nitrogen => {
            v(&[(2, 0, 0), (1, 32, -1), (0, 64, -2)])
        }
        (Column::Nitrogen, 1) => v(&[(2, 0, 0), (1, 3, -1), (0, 32, -2)]),
        (Column::Nitrogen, 2) if around.terminal_carbon_or_nitrogen > 0 => {
            v(&[(2, 0, 1), (1, 1, 0), (0, 32, -1)])
        }
        (Column::Nitrogen, 2) => v(&[(1, 0, 0), (0, 4, -1), (2, 2, 1)]),
        // Nitro and nitrate, again with two double bonds.
        (Column::Nitrogen, 3) if chalcogens >= 2 => v(&[(2, 0, 0), (1, 32, 1), (0, 64, 0)]),
        (Column::Nitrogen, 3) if chalcogens == 1 => v(&[(1, 0, 1), (0, 1, 0)]),
        (Column::Nitrogen, 3) => v(&[(0, 0, 0), (1, 1, 1), (2, 2, 0)]),
        (Column::Nitrogen, 4) => v(&[(0, 0, 1)]),
        (Column::Phosphorus, 1) => v(&[(2, 0, 0), (1, 2, -1)]),
        (Column::Phosphorus, 2) => v(&[(1, 0, 0), (0, 4, -1), (2, 2, 1)]),
        (Column::Phosphorus, 3) => v(&[(0, 0, 0), (1, 1, 1), (2, 2, 0)]),
        (Column::Phosphorus, 4) if chalcogens >= 3 => v(&[(3, 0, -2), (2, 32, -1), (1, 64, 0)]),
        (Column::Phosphorus, 4) if chalcogens == 2 => v(&[(2, 0, -1), (1, 32, 0), (3, 32, -2)]),
        (Column::Phosphorus, 4) => v(&[(1, 0, 0), (0, 1, 1), (2, 32, -1)]),
        (Column::Phosphorus, 6) => v(&[(0, 0, -1)]),
        (Column::Oxygen, 1) if around.beside_n_oxide_nitrogen => v(&[(0, 0, -1), (1, 1, 0)]),
        (Column::Oxygen, 1) => v(&[(1, 0, 0), (0, 1, -1), (2, 64, 1)]),
        (Column::Oxygen, 2) => v(&[(0, 0, 0), (1, 64, 1)]),
        (Column::Oxygen, 3) => v(&[(0, 0, 1)]),
        (Column::Sulfur, 1) if around.beside_n_oxide_nitrogen => v(&[(0, 0, -1), (1, 1, 0)]),
        (Column::Sulfur, 1) => v(&[(1, 0, 0), (0, 2, -1), (2, 64, 1)]),
        (Column::Sulfur, 2) => v(&[(0, 0, 0), (1, 64, 1), (2, 32, 0)]),
        (Column::Sulfur, 3) => v(&[(1, 0, 0), (0, 1, 1), (2, 2, 0), (3, 2, 0)]),
        (Column::Sulfur, 4) if chalcogens >= 3 => v(&[(3, 0, -1), (2, 32, 0), (1, 64, 1)]),
        (Column::Sulfur, 4) if chalcogens == 2 => v(&[(2, 0, 0), (3, 32, -1), (1, 64, 1)]),
        (Column::Sulfur, 4) => v(&[(2, 0, 0), (1, 2, 1), (0, 4, 2)]),
        // Chlorous, chloric, perchloric and their like.
        (Column::Halogen, n @ 2..=4) if chalcogens > 0 => {
            v(&[(n as u8 - 1, 0, 0), (0, 64, n as i8 - 1)])
        }
        (Column::Other, 4) if z == 5 => v(&[(0, 0, -1)]),
        _ => v(&[(0, 0, 0)]),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Column {
    Carbon,
    Nitrogen,
    Phosphorus,
    Oxygen,
    Sulfur,
    Halogen,
    Other,
}

fn column_of(z: u8) -> Column {
    match z {
        6 => Column::Carbon,
        7 => Column::Nitrogen,
        15 | 33 | 51 => Column::Phosphorus,
        8 => Column::Oxygen,
        16 | 34 | 52 => Column::Sulfur,
        17 | 35 | 53 => Column::Halogen,
        _ => Column::Other,
    }
}

/// One bond of the problem: the atoms, and what an order of 1, 2 or 3 costs by its length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge {
    pub a: usize,
    pub b: usize,
    pub misfit: [u32; 3],
}

/// Bonds whose orders are not settled by the valences, and every way they can be, as the orders
/// less one. Groups are independent of one another.
#[derive(Clone, Debug)]
pub(crate) struct Group {
    pub edges: Vec<usize>,
    pub options: Vec<Vec<u8>>,
}

/// The assignments found.
#[derive(Clone, Debug)]
pub(crate) struct Assignment {
    /// Per edge, its order less one: of the equally good assignments, the one that suits the
    /// lengths best.
    pub extra: Vec<u8>,
    /// What else it could be.
    pub groups: Vec<Group>,
    /// Whether the search had to drop partial assignments, or the list of options is not whole.
    pub truncated: bool,
}

/// Partial assignments that have used the atoms at the frontier alike. `ways` leads to all of them
/// with the smallest penalty: the state before, the edge added and its order less one.
struct State {
    penalty: u32,
    misfit: u32,
    /// The way with the smallest misfit.
    best: usize,
    ways: Vec<(usize, usize, u8)>,
}

/// The search over one connected component, as the graph of its states. The first state is the
/// empty assignment and the last the complete one.
struct Search {
    states: Vec<State>,
    truncated: bool,
}

const NO_EDGE: usize = usize::MAX;

impl Search {
    /// Follow the best way back from the complete assignment.
    fn best(&self, extra: &mut [u8]) {
        let mut at = self.states.len() - 1;
        while at != 0 {
            let s = &self.states[at];
            let (from, k, more) = s.ways[s.best];
            if k != NO_EDGE {
                extra[k] = more;
            }
            at = from;
        }
    }

    /// The edges that do not have the same order in every optimal assignment.
    fn varying(&self) -> Vec<usize> {
        let mut seen = vec![false; self.states.len()];
        let mut found: BTreeMap<usize, u8> = BTreeMap::new();
        let mut stack = vec![self.states.len() - 1];
        seen[self.states.len() - 1] = true;
        while let Some(at) = stack.pop() {
            for &(from, k, more) in &self.states[at].ways {
                if k != NO_EDGE {
                    *found.entry(k).or_default() |= 1 << more;
                }
                if !seen[from] {
                    seen[from] = true;
                    stack.push(from);
                }
            }
        }
        found
            .into_iter()
            .filter(|(_, orders)| orders.count_ones() > 1)
            .map(|(k, _)| k)
            .collect()
    }

    /// Optimal assignments of `edges` edges, up to [`MAX_OPTIONS`], and whether that is all.
    fn options(&self, edges: usize) -> (Vec<Vec<u8>>, bool) {
        let mut out = Vec::new();
        // Every way back is a different assignment, so there are no dead ends.
        let mut stack = vec![(self.states.len() - 1, vec![0u8; edges])];
        while let Some((at, extra)) = stack.pop() {
            if at == 0 {
                if out.len() == MAX_OPTIONS {
                    return (out, false);
                }
                out.push(extra);
                continue;
            }
            for &(from, k, more) in self.states[at].ways.iter().rev() {
                let mut extra = extra.clone();
                if k != NO_EDGE {
                    extra[k] = more;
                }
                stack.push((from, extra));
            }
        }
        (out, true)
    }
}

/// Choose an order for every edge such that every atom has one of its `allowed` valences, with the
/// smallest total penalty.
///
/// Atoms are settled one after another in breadth-first order. What has to be remembered between
/// them is only how much the atoms at the frontier have used so far, so the number of states grows
/// with the width of the molecule and not with its size. `None` when no assignment exists.
pub(crate) fn assign(atoms: usize, edges: &[Edge], allowed: &[Vec<Valence>]) -> Option<Assignment> {
    let largest: Vec<u8> = allowed.iter().map(|a| most(a)).collect();
    // Only bonds that can be more than single need deciding.
    let mut incident = vec![Vec::new(); atoms];
    for (k, e) in edges.iter().enumerate() {
        if largest[e.a] > 0 && largest[e.b] > 0 {
            incident[e.a].push(k);
            incident[e.b].push(k);
        }
    }

    let mut extra = vec![0u8; edges.len()];
    let mut varying = Vec::new();
    let mut truncated = false;
    let mut placed = vec![false; atoms];
    for seed in 0..atoms {
        if placed[seed] {
            continue;
        }
        let order = breadth_first(seed, edges, &incident);
        for &a in &order {
            placed[a] = true;
        }
        let search = search(&order, edges, &incident, allowed)?;
        search.best(&mut extra);
        varying.extend(search.varying());
        truncated |= search.truncated;
    }

    // With every other bond as it is, the groups of varying bonds that touch are problems of their
    // own.
    let mut groups = Vec::new();
    let mut left: Vec<usize> = varying;
    while let Some(first) = left.pop() {
        let mut group = vec![first];
        let mut at = 0;
        while let Some(&k) = group.get(at) {
            at += 1;
            let touches = |m: usize| {
                [edges[m].a, edges[m].b]
                    .iter()
                    .any(|x| *x == edges[k].a || *x == edges[k].b)
            };
            let (near, far) = left.into_iter().partition(|&m| touches(m));
            group.extend::<Vec<usize>>(near);
            left = far;
        }
        group.sort_unstable();
        let mut members: Vec<usize> = group
            .iter()
            .flat_map(|&k| [edges[k].a, edges[k].b])
            .collect();
        members.sort_unstable();
        members.dedup();
        let index = |a: usize| members.binary_search(&a).unwrap_or(0);
        let own: Vec<Vec<Valence>> = members
            .iter()
            .map(|&a| {
                let fixed: u8 = incident[a]
                    .iter()
                    .filter(|k| group.binary_search(k).is_err())
                    .map(|&k| extra[k])
                    .sum();
                allowed[a]
                    .iter()
                    .filter(|v| v.extra >= fixed)
                    .map(|v| Valence {
                        extra: v.extra - fixed,
                        ..*v
                    })
                    .collect()
            })
            .collect();
        let inner: Vec<Edge> = group
            .iter()
            .map(|&k| Edge {
                a: index(edges[k].a),
                b: index(edges[k].b),
                misfit: edges[k].misfit,
            })
            .collect();
        let mut incident = vec![Vec::new(); members.len()];
        for (k, e) in inner.iter().enumerate() {
            incident[e.a].push(k);
            incident[e.b].push(k);
        }
        let order = breadth_first(0, &inner, &incident);
        let search = search(&order, &inner, &incident, &own)?;
        let (options, whole) = search.options(inner.len());
        truncated |= search.truncated || !whole;
        groups.push(Group {
            edges: group,
            options,
        });
    }
    groups.sort_by(|x, y| x.edges.cmp(&y.edges));
    Some(Assignment {
        extra,
        groups,
        truncated,
    })
}

fn most(allowed: &[Valence]) -> u8 {
    allowed.iter().map(|v| v.extra).max().unwrap_or(0)
}

/// The atoms reachable from `seed`, breadth first from the far end, which keeps the frontier thin.
fn breadth_first(seed: usize, edges: &[Edge], incident: &[Vec<usize>]) -> Vec<usize> {
    let sweep = |from: usize| {
        let mut order = vec![from];
        let mut seen = std::collections::HashSet::from([from]);
        let mut at = 0;
        while let Some(&a) = order.get(at) {
            at += 1;
            for &k in &incident[a] {
                let b = edges[k].a + edges[k].b - a;
                if seen.insert(b) {
                    order.push(b);
                }
            }
        }
        order
    };
    let far = *sweep(seed).last().unwrap_or(&seed);
    sweep(far)
}

/// The states of one generation, by what they have used of the atoms at the frontier.
type Generation = BTreeMap<Vec<u8>, State>;

fn search(
    order: &[usize],
    edges: &[Edge],
    incident: &[Vec<usize>],
    allowed: &[Vec<Valence>],
) -> Option<Search> {
    // Slot of each atom in the frontier, given out when it is first met and taken back when done.
    let mut slot: BTreeMap<usize, usize> = BTreeMap::new();
    let mut free: Vec<usize> = Vec::new();
    let mut width = 0;
    let mut settled: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut out = Search {
        states: vec![State {
            penalty: 0,
            misfit: 0,
            best: 0,
            ways: Vec::new(),
        }],
        truncated: false,
    };
    let mut generation: Vec<(Vec<u8>, usize)> = vec![(Vec::new(), 0)];

    for &atom in order {
        let mut slot_of = |a: usize, slot: &mut BTreeMap<usize, usize>| {
            *slot.entry(a).or_insert_with(|| {
                free.pop().unwrap_or_else(|| {
                    width += 1;
                    width - 1
                })
            })
        };
        let here = slot_of(atom, &mut slot);
        for &k in &incident[atom] {
            let other = edges[k].a + edges[k].b - atom;
            if settled.contains(&other) {
                continue;
            }
            let there = slot_of(other, &mut slot);
            let (max_here, max_there) = (most(&allowed[atom]), most(&allowed[other]));
            let mut next = Generation::new();
            for (used, from) in &generation {
                let (penalty, misfit) = (out.states[*from].penalty, out.states[*from].misfit);
                for more in 0..=2u8 {
                    let mut used = used.clone();
                    used.resize(used.len().max(here + 1).max(there + 1), 0);
                    if used[here] + more > max_here || used[there] + more > max_there {
                        break;
                    }
                    used[here] += more;
                    used[there] += more;
                    let misfit = misfit + edges[k].misfit[usize::from(more)];
                    keep(&mut next, used, penalty, misfit, (*from, k, more));
                }
            }
            generation = out.adopt(next);
        }
        // The atom's bonds are all decided.
        let mut next = Generation::new();
        for (used, from) in &generation {
            let mut used = used.clone();
            used.resize(used.len().max(here + 1), 0);
            let valence = allowed[atom]
                .iter()
                .find(|v| v.extra == used[here] && v.penalty != FORBIDDEN);
            let Some(v) = valence else { continue };
            used[here] = 0;
            let (penalty, misfit) = (out.states[*from].penalty, out.states[*from].misfit);
            keep(
                &mut next,
                used,
                penalty + v.penalty,
                misfit,
                (*from, NO_EDGE, 0),
            );
        }
        generation = out.adopt(next);
        settled.insert(atom);
        slot.remove(&atom);
        free.push(here);
    }
    // Nothing is at the frontier any more, so what is left is one state, the last.
    (!generation.is_empty()).then_some(out)
}

impl Search {
    /// Number the states of a generation, dropping the worst if there are too many.
    fn adopt(&mut self, generation: Generation) -> Vec<(Vec<u8>, usize)> {
        let mut all: Vec<(Vec<u8>, State)> = generation.into_iter().collect();
        if all.len() > MAX_STATES {
            self.truncated = true;
            all.sort_by(|x, y| {
                let rank = |s: &(Vec<u8>, State)| (s.1.penalty, s.1.misfit);
                rank(x).cmp(&rank(y)).then_with(|| x.0.cmp(&y.0))
            });
            all.truncate(MAX_STATES);
        }
        all.into_iter()
            .map(|(used, state)| {
                self.states.push(state);
                (used, self.states.len() - 1)
            })
            .collect()
    }
}

/// Add one more way to a frontier, unless there is a cheaper one.
fn keep(states: &mut Generation, key: Vec<u8>, penalty: u32, misfit: u32, way: (usize, usize, u8)) {
    let new = |way| State {
        penalty,
        misfit,
        best: 0,
        ways: vec![way],
    };
    match states.get_mut(&key) {
        Some(old) if old.penalty < penalty => {}
        Some(old) if old.penalty == penalty => {
            if misfit < old.misfit {
                old.misfit = misfit;
                old.best = old.ways.len();
            }
            old.ways.push(way);
        }
        Some(old) => *old = new(way),
        None => {
            states.insert(key, new(way));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every optimal assignment, by counting through all of them.
    fn exhaustive(atoms: usize, edges: &[Edge], allowed: &[Vec<Valence>]) -> Option<Vec<Vec<u8>>> {
        let mut best: Option<(u32, Vec<Vec<u8>>)> = None;
        for code in 0..3usize.pow(edges.len() as u32) {
            let extra: Vec<u8> = (0..edges.len())
                .map(|k| (code / 3usize.pow(k as u32) % 3) as u8)
                .collect();
            let mut penalty = 0;
            let fits = (0..atoms).all(|a| {
                let used: u8 = edges
                    .iter()
                    .zip(&extra)
                    .filter(|(e, _)| e.a == a || e.b == a)
                    .map(|(_, &x)| x)
                    .sum();
                let v = allowed[a]
                    .iter()
                    .find(|v| v.extra == used && v.penalty != FORBIDDEN);
                penalty += v.map_or(0, |v| v.penalty);
                v.is_some()
            });
            if !fits {
                continue;
            }
            match &mut best {
                Some((p, _)) if *p < penalty => {}
                Some((p, all)) if *p == penalty => all.push(extra),
                _ => best = Some((penalty, vec![extra])),
            }
        }
        best.map(|(_, mut all)| {
            all.sort();
            all
        })
    }

    #[test]
    fn the_search_finds_what_counting_through_finds() {
        let mut state = 12345u64;
        let mut random = |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let (mut solved, mut several) = (0, 0);
        for _ in 0..600 {
            let atoms = 3 + random(5) as usize;
            let mut edges = Vec::new();
            for a in 0..atoms {
                for b in a + 1..atoms {
                    if edges.len() < 9 && random(5) < 2 {
                        let misfit = [random(50) as u32, random(50) as u32, random(50) as u32];
                        edges.push(Edge { a, b, misfit });
                    }
                }
            }
            let allowed: Vec<Vec<Valence>> = (0..atoms)
                .map(|_| {
                    let first = random(3) as u8;
                    let v = |extra, penalty| Valence {
                        extra,
                        penalty,
                        charge: 0,
                    };
                    vec![
                        v(first, 0),
                        v((first + 1 + random(2) as u8) % 3, random(3) as u32),
                    ]
                })
                .collect();
            let want = exhaustive(atoms, &edges, &allowed);
            let got = assign(atoms, &edges, &allowed);
            assert_eq!(got.is_some(), want.is_some());
            let (Some(got), Some(want)) = (got, want) else {
                continue;
            };
            assert!(!got.truncated);
            // The groups, multiplied out, are all the optimal assignments and no others.
            let mut all = vec![got.extra.clone()];
            for g in &got.groups {
                all = all
                    .iter()
                    .flat_map(|x| {
                        g.options.iter().map(move |o| {
                            let mut x = x.clone();
                            for (&k, &v) in g.edges.iter().zip(o) {
                                x[k] = v;
                            }
                            x
                        })
                    })
                    .collect();
            }
            all.sort();
            assert_eq!(all, want);
            let misfit = |x: &[u8]| -> u32 {
                let of = |(e, &x): (&Edge, &u8)| e.misfit[usize::from(x)];
                edges.iter().zip(x).map(of).sum()
            };
            assert_eq!(
                misfit(&got.extra),
                want.iter().map(|x| misfit(x)).min().unwrap()
            );
            solved += 1;
            several += usize::from(want.len() > 1);
        }
        assert!(solved > 100 && several > 50, "{solved} {several}");
    }

    /// Row by row against antechamber's table: the penalties below [`UNUSUAL`], and no others.
    #[test]
    fn the_valences_are_those_of_antechamber() {
        let plain = Surroundings::default();
        let ends = |n| Surroundings {
            terminal_chalcogens: n,
            ..plain
        };
        let of_n_oxide = Surroundings {
            beside_n_oxide_nitrogen: true,
            ..plain
        };
        let middle = Surroundings {
            terminal_carbon_or_nitrogen: 1,
            ..plain
        };
        // Element, neighbours, surroundings, and (valence, penalty) as `APS.DAT` has them.
        type Row = (u8, usize, Surroundings, &'static [(usize, u32)]);
        let rows: &[Row] = &[
            // Of a carbon with one neighbour the file also has valence 4, a carbon with a
            // quadruple bond.
            (6, 1, plain, &[(3, 1)]),
            (6, 2, plain, &[(4, 0)]),
            (6, 3, plain, &[(4, 0)]),
            (6, 4, plain, &[(4, 0)]),
            (6, 3, ends(2), &[(5, 0)]),
            (14, 4, plain, &[(4, 0)]),
            (7, 1, plain, &[(2, 3), (3, 0)]),
            (7, 2, plain, &[(2, 4), (3, 0), (4, 2)]),
            (7, 2, middle, &[(3, 1), (4, 0)]),
            (7, 3, plain, &[(3, 0), (4, 1), (5, 2)]),
            (7, 3, ends(1), &[(3, 1), (4, 0)]),
            (7, 3, ends(2), &[(5, 0)]),
            (7, 4, plain, &[(4, 0)]),
            (8, 1, plain, &[(1, 1), (2, 0)]),
            (8, 1, of_n_oxide, &[(1, 0), (2, 1)]),
            (8, 2, plain, &[(2, 0)]),
            (15, 1, plain, &[(2, 2), (3, 0)]),
            (15, 2, plain, &[(2, 4), (3, 0), (4, 2)]),
            (15, 3, plain, &[(3, 0), (4, 1), (5, 2)]),
            (15, 4, plain, &[(4, 1), (5, 0)]),
            (15, 4, ends(1), &[(4, 1), (5, 0)]),
            (15, 4, ends(2), &[(6, 0)]),
            (15, 4, ends(3), &[(7, 0)]),
            (16, 1, plain, &[(1, 2), (2, 0)]),
            (16, 1, of_n_oxide, &[(1, 0), (2, 1)]),
            (16, 2, plain, &[(2, 0)]),
            (16, 3, plain, &[(3, 1), (4, 0), (5, 2), (6, 2)]),
            (16, 4, plain, &[(4, 4), (5, 2), (6, 0)]),
            (16, 4, ends(2), &[(6, 0)]),
            (16, 4, ends(3), &[(7, 0)]),
            (17, 1, plain, &[(1, 0)]),
        ];
        for &(z, neighbours, around, row) in rows {
            let ours = valences(
                z,
                Surroundings {
                    neighbours,
                    ..around
                },
            );
            let mut ours: Vec<(usize, u32)> = ours
                .iter()
                .filter(|v| v.penalty < UNUSUAL)
                .map(|v| (neighbours + usize::from(v.extra), v.penalty))
                .collect();
            ours.sort_unstable();
            assert_eq!(ours, row, "Z {z}, {neighbours} neighbours, {around:?}");
        }
    }
}
