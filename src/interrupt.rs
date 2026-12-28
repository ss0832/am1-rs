// SPDX-License-Identifier: GPL-3.0-or-later

//! Stopping a calculation from outside.
//!
//! A long calculation called from Python has to answer Ctrl-C, and the interpreter only notes that
//! the key was pressed. So the calculation runs under a [`Token`]; whoever started it can
//! [`Token::stop`] it, and every iterative solver looks at the token once per iteration and gives
//! up with [`Am1Error::Interrupted`].
//!
//! A program that uses the crate from Rust need not know about any of this: without a token there
//! is nothing to stop.

use crate::error::{Am1Error, Result};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// The switch that stops one calculation. Clones are the same switch.
#[derive(Clone, Debug, Default)]
pub struct Token(Option<Arc<AtomicBool>>);

thread_local! {
    static CURRENT: RefCell<Token> = const { RefCell::new(Token(None)) };
}

impl Token {
    pub fn new() -> Self {
        Self(Some(Arc::new(AtomicBool::new(false))))
    }

    /// The token the calculation on this thread runs under. Work handed to other threads takes it
    /// along: it is this thread's, not theirs.
    pub fn current() -> Self {
        CURRENT.with(|t| t.borrow().clone())
    }

    pub fn stop(&self) {
        if let Some(flag) = &self.0 {
            flag.store(true, Ordering::Relaxed);
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.0.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
    }

    /// [`Am1Error::Interrupted`] once [`Self::stop`] has been called.
    pub fn check(&self) -> Result<()> {
        if self.is_stopped() {
            return Err(Am1Error::Interrupted);
        }
        Ok(())
    }

    /// Run `f` with this as [`Token::current`].
    pub fn scope<R>(&self, f: impl FnOnce() -> R) -> R {
        /// Puts the old token back, also when `f` panics.
        struct Restore(Token);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.with(|t| t.swap(&RefCell::new(std::mem::take(&mut self.0))));
            }
        }
        let _restore = Restore(CURRENT.with(|t| t.replace(self.clone())));
        f()
    }
}

/// [`Token::check`] on the calculation of this thread.
pub(crate) fn check() -> Result<()> {
    CURRENT.with(|t| t.borrow().check())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_token_stops_only_its_own_scope() {
        assert!(check().is_ok());
        let token = Token::new();
        token.scope(|| {
            assert!(check().is_ok());
            Token::current().stop();
            assert!(matches!(check(), Err(Am1Error::Interrupted)));
            Token::new().scope(|| assert!(check().is_ok()));
            assert!(check().is_err());
        });
        assert!(check().is_ok());
        assert!(token.is_stopped());
    }

    #[test]
    fn every_kind_of_calculation_stops() {
        use crate::{Am1Options, Am1Parameters, Lattice, Molecule, Vec3};
        let p = Am1Parameters::standard().unwrap();
        let water = Molecule::from_xyz_str(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.471\nH 0 -0.757 -0.471\n",
            0.0,
        )
        .unwrap();
        let mut chain = water.clone();
        chain.cell = Some(
            Lattice::from_vectors(
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(0.0, 40.0, 0.0),
                Vec3::new(0.0, 0.0, 40.0),
                [true, false, false],
            )
            .unwrap(),
        );
        let scf = Am1Options::default();
        let pbc = crate::pbc::PbcOptions::default();
        let token = Token::new();
        token.stop();
        let stopped = |what: &str, r: Result<()>| {
            assert!(matches!(r, Err(Am1Error::Interrupted)), "{what}: {r:?}");
        };
        token.scope(|| {
            stopped("scf", crate::run_am1(&water, &p, &scf).map(drop));
            stopped(
                "periodic scf",
                crate::pbc::run_pbc_scf(&chain, &p, &pbc).map(drop),
            );
            let dc = crate::DcOptions::default();
            stopped(
                "divide and conquer",
                crate::run_divide_conquer(&water, &p, &scf, &dc).map(drop),
            );
        });
    }
}
