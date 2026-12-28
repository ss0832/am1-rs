// SPDX-License-Identifier: GPL-3.0-or-later
//! `am1_rs_cli`: the command line of am1-rs. See [`am1_rs::cli`].

use std::io::Write;

fn main() {
    let mut args = Vec::new();
    for a in std::env::args_os().skip(1) {
        match a.into_string() {
            Ok(a) => args.push(a),
            Err(a) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "error: not UTF-8: {}",
                    a.to_string_lossy()
                );
                std::process::exit(1);
            }
        }
    }
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let status = am1_rs::cli::run("am1_rs_cli", &args, &mut out, &mut std::io::stderr());
    // `exit` runs no destructors, and `run` has flushed what could be.
    std::process::exit(status);
}
