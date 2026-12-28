// SPDX-License-Identifier: GPL-3.0-or-later

//! Statements about the integer bookkeeping that are proven, not sampled.
//!
//! [Kani](https://model-checking.github.io/kani/) translates each harness and the code it calls into
//! a formula over every value of its inputs and shows that no assertion in it, no index, no overflow
//! check and no `unwrap` can fail. Run `cargo kani`; nothing here is part of a normal build.
//!
//! What is proven holds for the range written in the harness (`kani::assume`), which is also given in
//! `docs/methods.md`. Nothing is proven about the chemistry or about rounding: those are what the
//! tests are for.

use crate::bond_orders::{valences, Surroundings};
use crate::integrals::{pack, PACK};
use crate::lattice::ImageOffset;
use crate::linalg::Matrix;
use crate::neighbors::is_canonical;
use crate::scf_engine::Tri;

/// The table used in the innermost loops is the formula it stands for.
#[kani::proof]
fn the_pack_table_is_the_formula() {
    let (a, b): (usize, usize) = (kani::any(), kani::any());
    kani::assume(a < 4 && b < 4);
    assert_eq!(PACK[a][b], pack(a, b));
    assert!(PACK[a][b] < 10);
}

/// Two pairs of orbitals share a place exactly if they are the same pair, and the pairs below `n`
/// fill the places below `n (n + 1) / 2`. For indices below 4096.
#[kani::proof]
fn packed_pairs_do_not_collide() {
    let [a, b, c, d]: [u16; 4] = kani::any();
    let [a, b, c, d] = [a, b, c, d].map(usize::from);
    let n: usize = usize::from(kani::any::<u16>());
    kani::assume(n <= 4096 && a < n && b < n && c < n && d < n);
    let same = (a == c && b == d) || (a == d && b == c);
    assert_eq!(pack(a, b) == pack(c, d), same);
    assert!(pack(a, b) < n * (n + 1) / 2);
}

/// Of the two ways to write a pair of atoms in different cells, `(i, j, T)` and `(j, i, −T)`, the
/// neighbour list keeps exactly one, and of an atom with itself none. For all indices and all
/// translations whose negative exists.
#[kani::proof]
fn every_pair_is_counted_once() {
    let (i, j): (usize, usize) = (kani::any(), kani::any());
    let n: [i32; 3] = kani::any();
    kani::assume(n.iter().all(|&x| x != i32::MIN));
    let t = ImageOffset { n };
    let (forward, mirror) = (is_canonical(i, j, t), is_canonical(j, i, t.negated()));
    if i == j && t.is_origin() {
        assert!(!forward && !mirror);
    } else {
        assert!(forward != mirror);
    }
    assert!(t.negated().negated() == t);
}

/// A number of k points or images is given exactly if it is within the limit. For extents below
/// 2¹⁰, where the product can be written out, and never a panic for any.
#[kani::proof]
fn a_product_of_extents_is_exact_or_refused() {
    let n: [usize; 3] = kani::any();
    let most: usize = kani::any();
    let small = n.iter().all(|&x| x < 1 << 10);
    let found = crate::pbc::kpoints::count(n, most);
    if small {
        let exact = n[0] * n[1] * n[2];
        assert_eq!(found, (exact <= most).then_some(exact));
    }
}

/// The coordinates of a mesh of up to 24 points lie in `(−1/2, 1/2]`, no two are alike, and with
/// each its negative belongs to the mesh, which is what folding by time reversal rests on.
#[kani::proof]
fn a_mesh_is_its_own_time_reversal() {
    use crate::pbc::kpoints::mp_coordinate;
    let (r, s, n): (u8, u8, u8) = kani::any();
    let shifted: bool = kani::any();
    kani::assume(0 < n && n <= 24 && r < n && s < n);
    let at = |r: u8| mp_coordinate(usize::from(r), usize::from(n), shifted);
    let x = at(r);
    assert!(x > -0.5 && x <= 0.5);
    if r != s {
        assert!((x - at(s)).abs() > 0.04);
    }
    let mirror = if shifted { n - 1 - r } else { (n - r) % n };
    let sum = x + at(mirror);
    assert!(sum.abs() < 1.0e-9 || (sum - 1.0).abs() < 1.0e-9);
}

/// An atom of a supercell has a place of its own, inside the list. For up to 128 atoms to a cell and
/// 128 cells.
#[kani::proof]
fn supercell_atoms_do_not_collide() {
    use crate::pbc::phonon::supercell_atom_index as index;
    let [c, d, p, q, cells, nat]: [u8; 6] = kani::any();
    let [c, d, p, q, cells, nat] = [c, d, p, q, cells, nat].map(usize::from);
    kani::assume(cells <= 128 && nat <= 128 && c < cells && d < cells && p < nat && q < nat);
    assert!(index(c, p, nat) < cells * nat);
    assert_eq!(index(c, p, nat) == index(d, q, nat), c == d && p == q);
}

/// What a DIIS history keeps of a symmetric or antisymmetric matrix is all of it, bit by bit. For the
/// 2 × 2 and 3 × 3 matrices of any numbers.
fn a_packed_matrix_comes_back(n: usize, symmetric: bool) {
    let kind = if symmetric {
        Tri::Symmetric
    } else {
        Tri::Antisymmetric
    };
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v: f64 = kani::any();
            kani::assume(!v.is_nan());
            if i != j {
                m[(i, j)] = v;
                m[(j, i)] = if symmetric { v } else { -v };
            } else if symmetric {
                m[(i, i)] = v;
            }
        }
    }
    let packed = kind.pack(&m);
    assert_eq!(packed.len(), kind.len(n));
    let back = kind.unpack(&packed, n);
    for i in 0..n {
        for j in 0..n {
            assert!(back[(i, j)] == m[(i, j)]);
        }
    }
}

#[kani::proof]
#[kani::unwind(10)]
fn a_packed_symmetric_matrix_comes_back() {
    a_packed_matrix_comes_back(2, true);
    a_packed_matrix_comes_back(3, true);
}

#[kani::proof]
#[kani::unwind(10)]
fn a_packed_antisymmetric_matrix_comes_back() {
    a_packed_matrix_comes_back(2, false);
    a_packed_matrix_comes_back(3, false);
}

/// Every atom has a valence to start from, whatever it is and whatever surrounds it: the first is
/// free or the cheapest, no two of them add the same number of bonds, and none adds more than
/// four. For all elements and up to 255 neighbours.
#[kani::proof]
#[kani::unwind(8)]
fn every_atom_has_a_valence() {
    let around = Surroundings {
        neighbours: usize::from(kani::any::<u8>()),
        terminal_chalcogens: usize::from(kani::any::<u8>()),
        terminal_carbon_or_nitrogen: usize::from(kani::any::<u8>()),
        beside_two_coordinate_nitrogen: kani::any(),
        beside_n_oxide_nitrogen: kani::any(),
    };
    let found = valences(kani::any(), around);
    assert!(!found.is_empty());
    let (i, j): (usize, usize) = kani::any();
    kani::assume(i < found.len() && j < i);
    assert!(found[0].penalty <= found[i].penalty);
    assert!(found[i].extra != found[j].extra);
    assert!(found[i].extra <= 4 && found[0].extra <= 4);
}

/// The occupation reported as furthest from whole is that. For lists of up to 4, all of them finite.
#[kani::proof]
#[kani::unwind(6)]
fn the_worst_occupation_is_the_worst() {
    let list: [f64; 4] = kani::any();
    kani::assume(list.iter().all(|f| (0.0..=2.0).contains(f)));
    let n: usize = kani::any();
    kani::assume(n <= 4);
    let (at, distance) = crate::fermi::worst_fractional_occupation(&list[..n], 2.0);
    let k: usize = kani::any();
    kani::assume(k < n);
    assert!(list[k].min(2.0 - list[k]) <= distance);
    assert!(at < n && (distance == 0.0 || list[at].min(2.0 - list[at]) == distance));
}
