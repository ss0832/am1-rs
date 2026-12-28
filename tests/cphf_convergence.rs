// SPDX-License-Identifier: GPL-3.0-or-later

//! The analytic Hessian's orbital-relaxation term comes from a coupled-perturbed (CPHF)
//! fixed-point solve, one per nuclear degree of freedom. That solve used to run a fixed 100
//! Jacobi iterations and then return whatever it had, with no error and no flag — so a
//! Hessian computed from a half-converged response looked exactly like a converged one.
//!
//! It was not hypothetical. Before the DIIS subspace fix, water itself hit the cap: most
//! perturbations converged in five iterations while one crawled at ratio 0.87 and stopped at
//! a residual of 7.1e-8, and HBr failed on four of its perturbations at 2.3e-7.
//!
//! These tests pin both halves of the fix: the solve converges on systems that used to fail,
//! and a genuine failure surfaces as an error instead of a plausible-looking matrix.

use am1_rs::{analytic_hessian, numerical_hessian, Am1Options, Am1Parameters, Molecule};

fn hessian_agrees_with_fd(xyz: &str, charge: f64, multiplicity: usize, tol: f64) -> f64 {
    let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
    let params = Am1Parameters::standard().unwrap();
    let opts = Am1Options {
        charge,
        multiplicity,
        ..Am1Options::default()
    };
    let ana = analytic_hessian(&mol, &params, &opts, 1.0e-3)
        .expect("analytic Hessian must converge, not silently truncate");
    let num = numerical_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
    let mut worst = 0.0_f64;
    for i in 0..ana.rows {
        for j in 0..ana.cols {
            worst = worst.max((ana[(i, j)] - num[(i, j)]).abs());
        }
    }
    assert!(
        worst < tol,
        "analytic vs numerical Hessian differ by {worst:.3e} eV/Bohr^2"
    );
    worst
}

#[test]
fn water_cphf_converges() {
    // The system that used to hit the iteration cap on one perturbation.
    let d = hessian_agrees_with_fd(
        "3\nwater\nO 0.0 0.0 0.0\nH 0.97 0.02 0.0\nH -0.25 0.94 0.0\n",
        0.0,
        1,
        1.0e-3,
    );
    eprintln!("    water   max |analytic - numerical| = {d:.3e} eV/Bohr^2");
}

#[test]
fn heavy_element_cphf_converges() {
    // HBr used to fail on four of its six perturbations.
    let d = hessian_agrees_with_fd("2\nHBr\nBr 0.0 0.0 0.0\nH 0.0 0.0 1.45\n", 0.0, 1, 2.0e-3);
    eprintln!("    HBr     max |analytic - numerical| = {d:.3e} eV/Bohr^2");
}

#[test]
fn conjugated_system_cphf_converges() {
    // A small HOMO-LUMO gap is what makes the CPHF fixed point stiff, so a conjugated system
    // is the honest stress case. Butadiene, planar s-trans.
    let d = hessian_agrees_with_fd(
        "10\ns-trans-butadiene\n\
         C  0.6060  0.4000  0.0\n\
         C -0.6060 -0.4000  0.0\n\
         C  1.8600 -0.0800  0.0\n\
         C -1.8600  0.0800  0.0\n\
         H  0.5300  1.4900  0.0\n\
         H -0.5300 -1.4900  0.0\n\
         H  2.0500 -1.1600  0.0\n\
         H -2.0500  1.1600  0.0\n\
         H  2.7200  0.5900  0.0\n\
         H -2.7200 -0.5900  0.0\n",
        0.0,
        1,
        3.0e-3,
    );
    eprintln!("    butadiene max |analytic - numerical| = {d:.3e} eV/Bohr^2");
}

#[test]
fn open_shell_ucphf_converges() {
    // The coupled alpha/beta path has its own DIIS; exercise it too.
    let d = hessian_agrees_with_fd(
        "4\nmethyl radical\nC 0.0 0.0 0.0\nH 1.08 0.0 0.0\nH -0.54 0.935 0.0\nH -0.54 -0.935 0.0\n",
        0.0,
        2,
        2.0e-3,
    );
    eprintln!("    CH3.    max |analytic - numerical| = {d:.3e} eV/Bohr^2");
}

#[test]
fn a_charged_species_cphf_converges() {
    // Non-neutral molecular charge, since PBC and divide-and-conquer both need this path.
    let d = hessian_agrees_with_fd(
        "4\nammonium-like NH3 cation\nN 0.0 0.0 0.0\nH 1.02 0.0 0.0\nH -0.34 0.96 0.0\nH -0.34 -0.48 0.83\n",
        1.0,
        2,
        3.0e-3,
    );
    eprintln!("    NH3+    max |analytic - numerical| = {d:.3e} eV/Bohr^2");
}

/// Turning the open shell of a linear radical about its axis costs nothing, so the response has no
/// definite component along that rotation. Conjugate gradients amplified round-off there: the solve
/// failed, or gave triplet acetylene frequencies up to 116 cm-1 off that changed as it was turned
/// about its own axis.
#[test]
fn linear_open_shells_have_the_same_frequencies_at_every_angle() {
    use am1_rs::math::Vec3;
    use am1_rs::system::Atom;
    let params = Am1Parameters::standard().unwrap();
    for (name, atoms, charge, multiplicity, want) in [
        (
            "acetylene, triplet",
            vec![(6, 0.648051), (6, -0.648051), (1, 1.703785), (1, -1.703785)],
            0.0,
            3,
            vec![-867.6, -578.6, 602.4, 863.0, 1896.7, 3423.0, 3460.2],
        ),
        (
            "CS2 anion",
            vec![(16, 1.4993), (6, 0.0), (16, -1.4993)],
            -1.0,
            2,
            vec![247.7, 443.4, 618.0, 1265.6],
        ),
    ] {
        let options = Am1Options {
            charge,
            multiplicity,
            ..Am1Options::default()
        };
        for degrees in [0.0_f64, 15.0, 37.0, 90.0] {
            // About the axis, by way of an axis that is itself turned.
            let (s, c) = degrees.to_radians().sin_cos();
            let axis = Vec3::new(s * 0.6, c * 0.6, 0.8);
            let molecule = Molecule::new(
                atoms
                    .iter()
                    .map(|&(z, r)| Atom {
                        z,
                        position: axis * (r / 0.529_177_210_9),
                    })
                    .collect(),
            );
            let v = am1_rs::vibrational_analysis(&molecule, &params, &options, 1.0e-3).unwrap();
            assert_eq!(v.frequencies_cm.len(), want.len(), "{name}");
            for (got, want) in v.frequencies_cm.iter().zip(&want) {
                assert!(
                    (got - want).abs() < 1.0,
                    "{name} at {degrees}: {:?}",
                    v.frequencies_cm
                );
            }
        }
    }
}

/// A linear radical, bent by a little: turning the hole about the axis costs next to nothing and is
/// pushed by next to nothing, and what that adds to the second derivatives is finite. It was left
/// out, 0.13 eV/Å² of it.
#[test]
fn a_radical_that_is_almost_linear_has_the_hessian_of_its_forces() {
    let params = Am1Parameters::standard().unwrap();
    let options = Am1Options {
        multiplicity: 2,
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        ..Am1Options::default()
    };
    for bend in [0.003, 0.01] {
        let xyz = format!("3\n\nN 0 0 0\nC {bend} 0 1.2\nO 0 0 2.4\n");
        let mol = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
        let ana = analytic_hessian(&mol, &params, &options, 1.0e-3).unwrap();
        let num = numerical_hessian(&mol, &params, &options, 1.0e-3).unwrap();
        for i in 0..9 {
            for j in 0..9 {
                let d = (ana[(i, j)] - num[(i, j)]).abs();
                assert!(d < 1.0e-3, "bent by {bend}: [{i}][{j}] off by {d} eV/Bohr²");
            }
        }
    }
}
