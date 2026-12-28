# SPDX-License-Identifier: GPL-3.0-or-later

"""**Every mode against every combination of the options that apply to it**, run in process.

The command line's failure mode used to be a *combination*: a periodic `energy`, an `optimize`
that writes a file, an unrestricted `frequencies`. Nothing short of actually running the
combination finds those. What one option does is in ``tests/cli.rs``.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import pathlib

import pytest

pytest.importorskip("am1_rs")

from am1_rs.__main__ import main as python_cli_main  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- structures

WATER = """3
water
O   0.00000000   0.00000000   0.11730000
H   0.00000000   0.75720000  -0.46920000
H   0.00000000  -0.75720000  -0.46920000
"""

METHYL = """4
methyl radical
C   0.00000000   0.00000000   0.00000000
H   1.07900000   0.00000000   0.00000000
H  -0.53950000   0.93440000   0.00000000
H  -0.53950000  -0.93440000   0.00000000
"""

# A one-dimensional H2 chain, carrying its cell on the comment line. The bond is AM1's own
# 0.6766 A, so the structure is not up the repulsive wall; see `tests/pbc_phonon.rs`.
CHAIN = """2
H2 chain Lattice="60.0 0.0 0.0 0.0 60.0 0.0 0.0 0.0 3.0" pbc="F F T"
H   0.00000000   0.00000000   0.00000000
H   0.00000000   0.00000000   0.67660000
"""


@pytest.fixture(scope="module")
def structures(tmp_path_factory) -> dict[str, str]:
    directory = tmp_path_factory.mktemp("cli-matrix")
    out = {}
    for name, text in (("water", WATER), ("methyl", METHYL), ("chain", CHAIN)):
        path = directory / f"{name}.xyz"
        path.write_text(text, encoding="utf-8")
        out[name] = str(path)
    out["_dir"] = str(directory)
    return out


# --------------------------------------------------------------------------- the matrix

MODES = [
    "energy",
    "gradient",
    "optimize",
    "frequencies",
    "phonons",
    "charges",
    "orbitals",
    "ir",
    "molden",
]

#: Options that apply to any mode. Each entry is a complete flag group.
GENERAL = [
    [],
    ["--method", "rm1"],
    ["--rhf"],
    ["--uhf"],
    ["--reference", "auto"],
    ["--field", "0.0", "0.0", "0.002"],
    ["--charge", "0"],
]

#: Options that only mean something to one mode, keyed by it.
PER_MODE = {
    # Divide-and-conquer, on the three modes that accept it. `--dc-core 2` forces a real
    # partition out of a three-atom water rather than the degenerate one-subsystem case, which is
    # what a default core size gives on anything this small.
    "energy": [[], ["--dc"], ["--dc-core", "2", "--dc-buffer", "4.0"]],
    "gradient": [[], ["--dc-core", "2"]],
    "optimize": [[], ["--opt-output", "OUT.xyz"], ["--dc-core", "2"]],
    "molden": [
        [],
        ["--molden-output", "OUT.molden"],
        ["--molden-basis", "sto"],
        ["--molden-basis", "gto", "--molden-primitives", "3"],
        ["--molden-orthogonal"],
    ],
    "charges": [[], ["--mulliken"], ["--mol2-output", "OUT.mol2"]],
    "orbitals": [[], ["--orbital-coefficients"]],
}

#: How each structure is made periodic (or not) on the command line.
PERIODIC = {
    "molecular": [],
    "cell-flag": ["--cell", "8.0", "--kpts", "1", "1", "1"],
    "per-axis-z": ["--cell", "8.0", "--no-pbc", "--pbc-z", "--kpts", "1", "1", "2"],
    "per-axis-xy": ["--cell", "8.0", "--no-pbc", "--pbc-x", "--pbc-y", "--kpts", "2", "2", "1"],
    "pbc-token": ["--cell", "8.0", "--pbc", "xyz", "--kpts", "1", "1", "1"],
    "dropped": ["--cell", "8.0", "--no-pbc"],
}

#: Modes with no periodic implementation. They must *say so*, not ignore the cell.
MOLECULAR_ONLY = {"charges", "ir", "molden"}

#: Modes that need a cell, and must say so without one.
PERIODIC_ONLY = {"phonons"}

#: Refusals that are correct answers rather than defects.
#:
#: The matrix is a *crash* hunt: a traceback, a bare `KeyError`, or a mode that silently does the
#: wrong thing. A calculation that declines because the physics does not support it is the CLI
#: working. Each pattern is listed explicitly, so a **new** kind of failure still fails the test
#: rather than being swept in with these.
ACCEPTABLE_REFUSALS = (
    # An SCF that will not converge is a property of the system, not of the front end. An
    # open-shell radical in a periodic cell under RM1 is one such: it is a hard case and it is
    # allowed to say so.
    "did not converge",
    "diverged",
    # A mode asked for something the structure cannot supply, or the corrections do not cover.
    "AM1-BCC",
    "molecular only",
    "need a periodic cell",
    "not periodic",
    # The reference itself is unusable, so the response has no meaning; see `check_cphf`.
    "not positive definite",
    # A uniform field along a periodic axis has no bounded `F.R`.
    "periodic direction",
)

#: Modes that cost a Hessian, an optimization or a supercell. The point of the matrix is to reach
#: every *branch*, not to multiply out every flag against the slowest code in the crate, so these
#: get one structure and a short flag list. Without the split the matrix is forty minutes, which
#: is a test nobody runs, which is the same as not having one.
EXPENSIVE = {"gradient", "optimize", "frequencies", "ir", "phonons"}
EXPENSIVE_GENERAL = [[], ["--method", "rm1"], ["--field", "0.0", "0.0", "0.002"]]


def _substitute(flags: list[str], directory: str) -> list[str]:
    """Point every output-file placeholder at the temporary directory."""
    return [
        os.path.join(directory, f) if f.startswith("OUT.") else f for f in flags
    ]


def commands(structures: dict[str, str]) -> list[tuple[str, list[str]]]:
    """Every (label, argv) the matrix covers."""
    directory = structures["_dir"]
    out: list[tuple[str, list[str]]] = []
    for mode in MODES:
        expensive = mode in EXPENSIVE
        structures_here = ("water", "chain") if expensive else ("water", "methyl", "chain")
        for structure in structures_here:
            spin = ["--multiplicity", "2", "--uhf"] if structure == "methyl" else []
            for periodic_name, periodic in PERIODIC.items():
                if expensive and periodic_name in ("pbc-token", "per-axis-xy"):
                    continue
                # The chain carries its own cell; adding `--cell` on top is covered by the
                # `cell-flag` entry, and repeating it for every other entry only re-runs the
                # same thing.
                if structure == "chain" and periodic_name not in ("molecular", "dropped"):
                    continue
                if structure != "chain" and periodic_name == "dropped":
                    continue
                for general in EXPENSIVE_GENERAL if expensive else GENERAL:
                    # `--rhf` and an open-shell doublet are contradictory, and the CLI is right
                    # to refuse; that refusal is covered once in `tests/cli.rs`.
                    if spin and ("--rhf" in general or "--reference" in general):
                        continue
                    for specific in PER_MODE.get(mode, [[]]):
                        cell = periodic
                        if "--kpts" in cell and (mode == "phonons" or "--dc" in "".join(specific)):
                            # Neither samples a mesh, and both say so.
                            cell = cell[: cell.index("--kpts")]
                        argv = (
                            [mode, structures[structure]]
                            + cell
                            + general
                            + _substitute(specific, directory)
                            + spin
                        )
                        label = (
                            f"{mode}/{structure}/{periodic_name}/"
                            f"{'+'.join(general) or 'plain'}/"
                            f"{'+'.join(specific) or 'plain'}"
                        )
                        out.append((label, argv))
    return out


def run_in_process(argv: list[str]) -> tuple[int, str, str]:
    """The Python CLI without an interpreter start, so the matrix is affordable."""
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = python_cli_main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def test_every_combination_exits_cleanly(structures) -> None:
    """No traceback, no bare exception name, from any combination.
    """
    failures = []
    for label, argv in commands(structures):
        try:
            code, out, err = run_in_process(argv)
        except BaseException as exc:  # noqa: BLE001 - a crash is the thing being tested
            failures.append(f"{label}: raised {type(exc).__name__}: {exc}")
            continue
        if "Traceback" in err:
            failures.append(f"{label}: printed a traceback\n{err}")
            continue
        mode = argv[0]
        periodic = _is_periodic(argv)
        if mode in MOLECULAR_ONLY and periodic:
            if code == 0:
                failures.append(f"{label}: a molecular-only mode accepted a periodic cell")
            elif "molecular only" not in err:
                failures.append(f"{label}: refused, but not for the stated reason: {err.strip()}")
            continue
        if mode in PERIODIC_ONLY and not periodic:
            if code == 0:
                failures.append(f"{label}: a periodic-only mode accepted a molecule")
            elif "need a periodic cell" not in err:
                failures.append(f"{label}: refused, but not for the stated reason: {err.strip()}")
            continue
        if code != 0:
            # A refusal the physics justifies is the CLI working; anything else is not.
            if not any(reason in err for reason in ACCEPTABLE_REFUSALS):
                failures.append(f"{label}: exited {code}: {err.strip()[:200]}")
            elif not err.strip():
                failures.append(f"{label}: exited {code} without saying why")
            continue
        if not out.strip():
            failures.append(f"{label}: printed nothing")
    assert not failures, (
        f"{len(failures)} of {len(commands(structures))} combinations failed:\n"
        + "\n".join(failures[:40])
    )


def _is_periodic(argv: list[str]) -> bool:
    """Whether this command line ends up with a cell — the CLI's own resolution order."""
    if "--no-pbc" in argv and not any(f in argv for f in ("--pbc-x", "--pbc-y", "--pbc-z")):
        after = argv[argv.index("--no-pbc") + 1 :]
        if not any(f.startswith("--pbc") for f in after):
            return False
    if "--cell" in argv:
        return True
    # The chain carries a Lattice= on its comment line.
    return any(a.endswith("chain.xyz") for a in argv)
