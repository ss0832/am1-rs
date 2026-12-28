#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile every Rust block of the documentation.

    python tools/check_doc_examples.py

Each block becomes a function of a throwaway crate that depends on this one, with the variables a
fragment takes for granted passed in. Nothing is run: the blocks open files and relax structures. The
Python blocks are run by ``tests/test_doc_examples.py``.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = """\
#![allow(unused, clippy::all)]
use am1_rs::*;
type Any<T> = std::result::Result<T, Box<dyn std::error::Error>>;
"""

# What a fragment may name without having made it. A binding the block makes itself shadows these.
CONTEXT = """\
    use am1_rs::pbc::{phonon::ForceConstants, *};
    use am1_rs::optimizer::*;
    let (a, b, c) = (12.0, 12.0, 40.0);
    let params = Am1Parameters::standard()?;
    let mol = Molecule::from_xyz_file("examples/water.xyz", 0.0)?;
    let molecule = mol.clone();
    let cell = Lattice::from_vectors(
        Vec3::new(a, 0.0, 0.0), Vec3::new(0.0, b, 0.0), Vec3::new(0.0, 0.0, c), [true; 3])?;
    let crystal = mol.clone().with_cell(cell);
    let slab = crystal.clone();
    let scf_opts = Am1Options::default();
    let dc_options = DcOptions::default();
    let dof = 0usize;
    let q = KPoint { fractional: [0.0; 3], weight: 1.0 };
"""

PERIODIC = "    let opts = PbcOptions::default();\n"
MOLECULAR = "    let opts = Am1Options::default();\n"
NEEDS = {
    "res.": "    let res = optimize(&mol, &params, &opts, &OptOptions::default())?;\n",
    "fc.": "    let fc = ForceConstants::from_supercell(&crystal, &params, &scf_opts, [2, 2, 2])?;\n",
}


def functions():
    for doc in ["README.md", *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "docs").glob("*.md"))]:
        text = (ROOT / doc).read_text(encoding="utf-8")
        for m in re.finditer(r"^```rust\n(.*?)^```", text, re.S | re.M):
            line, code = text[: m.start()].count("\n") + 2, m.group(1)
            name = f"b_{re.sub(r'[^a-z0-9]', '_', doc.lower())}_{line}"
            if "fn main" in code:
                yield doc, line, f"mod {name} {{\n{code}\n}}\n"
                continue
            if re.fullmatch(r"\s*(//[^\n]*\n|use [^;]*;\s*)*", code):
                yield doc, line, f"mod {name} {{\n{code}\n}}\n"
                continue
            periodic = "&crystal" in code and "scf_opts" not in code.split("&crystal")[0]
            setup = CONTEXT + (PERIODIC if periodic else MOLECULAR)
            for use, made in NEEDS.items():
                if re.search(rf"\b{re.escape(use)}", code) and f"let {use[:-1]}" not in code:
                    setup += made
            yield doc, line, f"fn {name}() -> Any<()> {{\n{setup}{{\n{code}\n}}\n    Ok(())\n}}\n"


def main() -> int:
    blocks = list(functions())
    with tempfile.TemporaryDirectory() as tmp:
        crate = Path(tmp)
        (crate / "src").mkdir()
        (crate / "Cargo.toml").write_text(
            '[package]\nname = "doc-examples"\nversion = "0.0.0"\nedition = "2021"\n'
            f'[dependencies]\nam1-rs = {{ path = "{ROOT.as_posix()}" }}\n[workspace]\n'
        )
        (crate / "Cargo.lock").write_bytes((ROOT / "Cargo.lock").read_bytes())
        source = PRELUDE + "".join(body for _, _, body in blocks)
        (crate / "src" / "lib.rs").write_text(source, encoding="utf-8")
        run = subprocess.run(
            ["cargo", "check", "--quiet", "--message-format=short"], cwd=crate, capture_output=True, text=True
        )
    if run.returncode:
        print(run.stderr)
        lines = source.splitlines()
        for number in sorted({int(n) for n in re.findall(r"src/lib\.rs:(\d+):", run.stderr)}):
            home = next((l for l in reversed(lines[:number]) if re.match(r"(fn|mod) b_", l)), "")
            print(f"{home.split('(')[0].split(' {')[0]}: {lines[number - 1].strip()}")
        return 1
    print(f"{len(blocks)} Rust blocks compile")
    return 0


if __name__ == "__main__":
    sys.exit(main())
