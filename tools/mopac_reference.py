#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Recompute a reference file of tests/mopac_points.rs with a MOPAC executable.

    python tools/mopac_reference.py --mopac /path/to/mopac points    tests/data/mopac_points.txt
    python tools/mopac_reference.py --mopac /path/to/mopac optimized tests/data/mopac_optimized.txt

Reads the structures, charges and multiplicities already in the file, runs MOPAC on each and
writes the file back with MOPAC's numbers. Only the standard library is used. The files in the
repository come from MOPAC 23.2.6 as distributed on conda-forge (`mopac=23.2.6`).

The `kind` column of the points file says how the two programs compare and is left as it is: it is
a statement about this crate, not something MOPAC can produce.
"""

import argparse
import concurrent.futures
import pathlib
import re
import subprocess
import tempfile

MULTIPLICITY = ["", "", "DOUBLET", "TRIPLET", "QUARTET", "QUINTET", "SEXTET", "SEPTET"]
LINEAR = {"C2H2", "CO2", "HCN", "OH", "O2"}


def run(mopac, method, charge, multiplicity, atoms, extra):
    """Run one job; return a function that looks up numbers in its AUX file."""
    spin = f"UHF {MULTIPLICITY[multiplicity]}" if multiplicity > 1 else ""
    # NOMM: leave out the molecular-mechanics correction to peptide torsions.
    keywords = (
        f"{method.upper()} {extra} {spin} CHARGE={charge} XYZ PRECISE RELSCF=0.001 GEO-OK "
        "NOREOR NOSYM NOMM LET THREADS=1 AUX(PRECISION=9)"
    )
    geometry = "".join(f"{s} {x} 1 {y} 1 {z} 1\n" for s, x, y, z in atoms)
    with tempfile.TemporaryDirectory() as folder:
        job = pathlib.Path(folder) / "job.mop"
        job.write_text(f"{keywords}\nreference\n\n{geometry}")
        subprocess.run([mopac, str(job)], capture_output=True, check=False, timeout=600)
        aux = job.with_suffix(".aux").read_text()

    def numbers(key):
        value = r"[-+]?[0-9][-+0-9.DE]*"
        found = re.search(re.escape(key) + rf"(?:\[\d+\])?=\s*((?:{value}\s*)+)", aux)
        return [float(v.replace("D", "E")) for v in found[1].split()] if found else []

    return numbers


def read(path):
    """Header comments and the cases as (head fields, atom rows, frequency line or None)."""
    comments, cases = [], []
    lines = iter(pathlib.Path(path).read_text().splitlines())
    for line in lines:
        if line.startswith("#"):
            comments.append(line)
            continue
        head = line.split()
        atoms = [next(lines).split() for _ in range(int(head[-1]))]
        if len(head) == 6:
            next(lines)
        cases.append((head, atoms))
    return comments, cases


def point(mopac, head, atoms):
    name, method, charge, multiplicity, kind, _, count = head
    xyz = [a[:4] for a in atoms]
    get = run(mopac, method, charge, int(multiplicity), xyz, "1SCF GRADIENTS")
    heat = get("HEAT_OF_FORMATION:KCAL/MOL")[0]
    rows = [" ".join(a) for a in xyz]
    if kind == "full":
        q, g = get("ATOM_CHARGES"), get("GRADIENTS:KCAL/MOL/ANGSTROM")
        rows = [
            f"{r} {q[i]:.5f} " + " ".join(f"{v:.4f}" for v in g[3 * i : 3 * i + 3])
            for i, r in enumerate(rows)
        ]
    return [f"{name} {method} {charge} {multiplicity} {kind} {heat:.5f} {count}", *rows]


def optimized(mopac, head, atoms):
    name, method, charge, multiplicity, _, count = head
    get = run(mopac, method, charge, int(multiplicity), [a[:4] for a in atoms], "OPT GNORM=0.01")
    heat, x = get("HEAT_OF_FORMATION:KCAL/MOL")[0], get("ATOM_X_OPT:ANGSTROMS")
    xyz = [[a[0], *(f"{v:.6f}" for v in x[3 * i : 3 * i + 3])] for i, a in enumerate(atoms)]
    force = run(mopac, method, charge, int(multiplicity), xyz, "FORCE")
    modes = 3 * int(count) - (5 if name in LINEAR else 6)
    frequencies = " ".join(f"{v:.2f}" for v in force("VIB._FREQ:CM(-1)")[:modes])
    return [
        f"{name} {method} {charge} {multiplicity} {heat:.4f} {count}",
        *(" ".join(a) for a in xyz),
        f"frequencies {frequencies}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mopac", required=True, help="the MOPAC executable")
    parser.add_argument("--output", help="write here instead of back to FILE")
    parser.add_argument("what", choices=["points", "optimized"])
    parser.add_argument("file")
    args = parser.parse_args()
    comments, cases = read(args.file)
    job = point if args.what == "points" else optimized
    with concurrent.futures.ThreadPoolExecutor() as pool:
        blocks = list(pool.map(lambda c: job(args.mopac, *c), cases))
    text = "\n".join(comments + [line for block in blocks for line in block]) + "\n"
    pathlib.Path(args.output or args.file).write_text(text)


if __name__ == "__main__":
    main()
