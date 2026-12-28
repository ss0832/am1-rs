// SPDX-License-Identifier: GPL-3.0-or-later

//! **A dense crystal's SCF, which used to stall under every accelerator, converges.**
//!
//! The frozen-phonon path runs the *molecular* SCF over a supercell, so every phonon calculation
//! on a solid goes through this solver. Zincblende AlP defeated it through 0.2.3: with a gap of
//! 183 eV and a DIIS weight of exactly 1.00, `|[F,P]|` settled at 3.8 and stayed there, under
//! plain iteration, CDIIS and the A-DIIS hybrid alike. This file used to conclude from that
//! pattern that the fixed point was unreachable and the model outside its domain.
//!
//! That conclusion was wrong, and it is worth keeping the reason. All three share the aufbau
//! step, and it was the aufbau step that cycled: none of them ever asked whether the energy was
//! going down. The direct minimization behind them now does (`src/scf_engine.rs`), and the state
//! it finds is the same from all three.

use am1_rs::lattice::Lattice;
use am1_rs::math::Vec3;
use am1_rs::scf::{run_am1, Am1Options, ScfAccelerator};
use am1_rs::{Am1Parameters, Atom, Molecule};

const ANG: f64 = am1_rs::constants::ANGSTROM_TO_BOHR;

/// Zincblende AlP in its two-atom fcc primitive cell — a dense, gapped, entirely ordinary
/// semiconductor, and one the molecular solver could not converge through 0.2.3.
fn alp() -> Molecule {
    let a = 5.463 * ANG;
    Molecule::new(vec![
        Atom {
            z: 13,
            position: Vec3::zero(),
        },
        Atom {
            z: 15,
            position: Vec3::new(a / 4.0, a / 4.0, a / 4.0),
        },
    ])
    .with_cell(
        Lattice::from_vectors(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
            [true, true, true],
        )
        .unwrap(),
    )
}

fn options(accel: ScfAccelerator) -> Am1Options {
    Am1Options {
        realspace_cutoff: 40.0,
        exchange_cutoff: Some(20.0),
        max_scf: 400,
        accelerator: accel,
        // Two atoms at Γ with the exchange summed far past the cell is a meaningless energy and a
        // very hard fixed point, and only the second is wanted here.
        limit_exchange_to_mesh: false,
        ..Am1Options::default()
    }
}

#[test]
fn every_accelerator_converges_a_dense_crystal_to_one_state() {
    let params = Am1Parameters::standard().unwrap();
    let mol = alp();
    let mut outcomes = Vec::new();
    for (name, accel) in [
        ("none", ScfAccelerator::None),
        ("cdiis", ScfAccelerator::Cdiis),
        ("adiis->cdiis", ScfAccelerator::AdiisCdiis),
    ] {
        let r = run_am1(&mol, &params, &options(accel));
        match &r {
            Ok(res) => eprintln!(
                "    {name:14} converged in {:4} iterations, E = {:.6} eV",
                res.iterations, res.total_ev
            ),
            Err(e) => eprintln!("    {name:14} FAILED: {e}"),
        }
        outcomes.push((name, r.ok().map(|r| r.total_ev)));
    }
    let energies: Vec<f64> = outcomes
        .iter()
        .map(|(name, r)| r.unwrap_or_else(|| panic!("`{name}` does not converge zincblende AlP")))
        .collect();
    for e in &energies {
        assert!(
            (e - energies[0]).abs() < 1.0e-5,
            "the accelerators converge to different states: {outcomes:?}"
        );
    }
}

/// A failure has to *say* what it was.
///
/// The message used to be `error=NaN` for every non-convergence, from a hardcoded `f64::NAN` in
/// the error's `error` field — so the one number a user had to go on was a placeholder. It now
/// carries the last commutator norm, which is a measured quantity and the one the convergence
/// test is actually about.
#[test]
fn a_non_convergence_reports_the_residual_it_reached() {
    let params = Am1Parameters::standard().unwrap();
    let opts = Am1Options {
        // Far too few iterations to converge anything: the point is the message, not the physics.
        max_scf: 3,
        ..options(ScfAccelerator::AdiisCdiis)
    };
    let err = run_am1(&alp(), &params, &opts).unwrap_err();
    let text = format!("{err}");
    eprintln!("    {text}");
    assert!(
        !text.contains("NaN"),
        "the reported residual is still a placeholder: {text}"
    );
    match err {
        am1_rs::Am1Error::ScfNotConverged { error, .. } => assert!(
            error.is_finite() && error > 0.0,
            "the reported residual should be the measured one, got {error}"
        ),
        other => panic!("expected a non-convergence, got {other}"),
    }
}
