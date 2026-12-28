// SPDX-License-Identifier: GPL-3.0-or-later

//! What a real-space cutoff can and cannot do for a `1/R` lattice sum.
//!
//! This file records the limits of the pre-Ewald, Γ-only periodic path as measurements, so the
//! size of each approximation is on the record rather than assumed. It asserts only what is
//! actually true at this stage.
//!
//! ## Truncating the pair list: two schemes, each breaking what the other preserves
//!
//! * **By pair distance.** Slices through image shells — keeps an oxygen's attraction to a
//!   distant image while dropping a hydrogen's — so a neutral cell stops being neutral and the
//!   `1/R` monopole cancellation fails. Measured: a lone neutral carbon drifted by 5.7 Hartree.
//! * **By lattice translation.** Keeps whole images, so neutrality survives; this is what the
//!   code does. But a primitive cell and its supercell then sample different sets of physical
//!   separations, since the supercell's lattice is a sublattice with a coarser step.
//!
//! ## The exchange
//!
//! Separately from either, the two-centre exchange diverges at Γ and has to be tapered. The
//! taper is by distance alone — not by whether the partner is an image — because the same
//! physical pair is intra-cell in a supercell and an image pair in the primitive cell, and
//! keying on that would make a supercell disagree with itself.
//!
//! The measurements below are the reason `tests/pbc_gamma.rs` works at 12 Bohr and above.

use am1_rs::lattice::Lattice;
use am1_rs::math::Vec3;
use am1_rs::pbc::{run_pbc_scf, KMesh, PbcOptions};
use am1_rs::{run_am1, Am1Options, Am1Parameters, Atom, Molecule};

const ANG: f64 = am1_rs::constants::ANGSTROM_TO_BOHR;

fn water_atoms() -> Vec<Atom> {
    [
        (8u8, [0.0, 0.0, 0.0]),
        (1, [0.9614, 0.0, 0.0]),
        (1, [-0.2246, 0.9348, 0.0]),
    ]
    .iter()
    .map(|(z, r)| Atom {
        z: *z,
        position: Vec3::new(r[0], r[1], r[2]) * ANG,
    })
    .collect()
}

fn options(cutoff: f64, exchange: Option<f64>) -> Am1Options {
    Am1Options {
        realspace_cutoff: cutoff,
        exchange_cutoff: exchange,
        ..Am1Options::default()
    }
}

/// Primitive cell and its 1x2 supercell, both cubic-derived from edge `a`.
fn pair_of_cells(a: f64) -> (Molecule, Molecule) {
    let primitive = Molecule::new(water_atoms()).with_cell(Lattice::cubic(a).unwrap());
    let mut super_atoms = water_atoms();
    for atom in water_atoms() {
        super_atoms.push(Atom {
            z: atom.z,
            position: atom.position + Vec3::new(a, 0.0, 0.0),
        });
    }
    let supercell = Molecule::new(super_atoms).with_cell(
        Lattice::from_vectors(
            Vec3::new(2.0 * a, 0.0, 0.0),
            Vec3::new(0.0, a, 0.0),
            Vec3::new(0.0, 0.0, a),
            [true, true, true],
        )
        .unwrap(),
    );
    (primitive, supercell)
}

/// A supercell at Γ samples the zone where the primitive cell on the matching k-mesh does, so the
/// two energies are the same number computed twice. The primitive cell **at Γ** is a coarser
/// sampling, and its difference from them is the sampling error, which falls exponentially with
/// the cell: that is what the first column shows, and it used to be taken for a truncation error.
#[test]
fn a_supercell_is_its_primitive_cell_on_the_matching_mesh() {
    let params = Am1Parameters::standard().unwrap();
    eprintln!("        a      supercell/2 - primitive at Γ     - primitive on 2 x 1 x 1");
    let mut sampling = Vec::new();
    for a in [9.0_f64, 10.0, 12.0, 16.0] {
        let (primitive, supercell) = pair_of_cells(a);
        let exchange = Some(0.5 * a);
        let opts = options(72.0, exchange);
        let gamma = run_am1(&primitive, &params, &opts).unwrap().total_ev;
        let big = run_am1(&supercell, &params, &opts).unwrap().total_ev / 2.0;
        let mesh = run_pbc_scf(
            &primitive,
            &params,
            &PbcOptions {
                kmesh: KMesh::MonkhorstPack([2, 1, 1]),
                realspace_cutoff: 72.0,
                exchange_cutoff: exchange,
                e_tol: 1.0e-10,
                p_tol: 1.0e-9,
                ..PbcOptions::default()
            },
        )
        .unwrap()
        .total_ev;
        eprintln!("    {a:6.1}   {:+.3e}   {:+.3e}", big - gamma, big - mesh);
        assert!(
            (big - mesh).abs() < 2.0e-5,
            "at {a} Bohr the supercell and the k-mesh differ by {:.3e} eV",
            big - mesh
        );
        sampling.push((big - gamma).abs());
    }
    assert!(sampling[0] > 50.0 * sampling[2], "{sampling:?}");
}

#[test]
fn a_narrower_exchange_taper_recovers_the_tight_cell() {
    // Confirms the mechanism: at 9 Bohr the trouble is the taper window overlapping genuine
    // inter-molecular pairs, not the image bookkeeping. Moving the window below them restores
    // agreement by a factor of ~60, at the cost of discarding real exchange physics — which is
    // exactly the trade k-point sampling removes.
    let params = Am1Parameters::standard().unwrap();
    let (primitive, supercell) = pair_of_cells(9.0);
    let mut prev = f64::INFINITY;
    for exch in [8.0_f64, 5.0] {
        let opts = options(36.0, Some(exch));
        let p = run_am1(&primitive, &params, &opts).unwrap().total_ev;
        let s = run_am1(&supercell, &params, &opts).unwrap().total_ev / 2.0;
        eprintln!(
            "    exchange cutoff {exch:4.1} Bohr -> supercell delta {:+.3e} eV",
            s - p
        );
        prev = prev.min((s - p).abs());
    }
    assert!(
        prev < 0.05,
        "narrowing the taper should recover the tight cell; best was {prev:.3e} eV"
    );
}

#[test]
fn keeping_the_image_exchange_diverges() {
    // The headline limitation, stated as a measurement. With the image exchange kept, the
    // energy is not merely inaccurate: it is wrong by hundreds of eV and gets worse as the
    // cell shrinks, because the Γ-only density matrix does not decay.
    let params = Am1Parameters::standard().unwrap();
    let molecular = run_am1(
        &Molecule::new(water_atoms()),
        &params,
        &Am1Options::default(),
    )
    .unwrap()
    .total_ev;

    eprintln!("    cell    exchange kept    exchange tapered");
    for a in [20.0_f64, 30.0, 50.0] {
        let cell = Molecule::new(water_atoms()).with_cell(Lattice::cubic(a).unwrap());
        let kept = run_am1(
            &cell,
            &params,
            &Am1Options {
                limit_exchange_to_mesh: false,
                ..options(4.0 * a, None)
            },
        )
        .map(|r| r.total_ev - molecular)
        .unwrap_or(f64::NAN);
        let tapered = run_am1(&cell, &params, &options(4.0 * a, Some(8.0)))
            .map(|r| r.total_ev - molecular)
            .unwrap_or(f64::NAN);
        eprintln!("    {a:5.1}   {kept:+14.4} eV   {tapered:+14.6} eV");
        assert!(
            kept.abs() > 100.0,
            "at {a} Bohr the untapered exchange should be catastrophically wrong, got {kept:.3}"
        );
        assert!(
            tapered.abs() < 1.0,
            "at {a} Bohr the tapered result should be sane, got {tapered:.3}"
        );
    }
}
