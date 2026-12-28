# SPDX-License-Identifier: GPL-3.0-or-later
"""Every Python block of the documentation runs.

The blocks of one document run in order and share their names, as a reader would follow them. What a
fragment takes for granted (a molecule, a cell) is supplied below.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ["README.md", *sorted(f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md"))]

WATER = [[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]]


def blocks(document: str) -> list[tuple[int, str]]:
    text = (ROOT / document).read_text(encoding="utf-8")
    return [
        (text[: m.start()].count("\n") + 2, m.group(1))
        for m in re.finditer(r"^```python\n(.*?)^```", text, re.S | re.M)
    ]


def surroundings() -> dict:
    from ase import Atoms

    import am1_rs

    cell = np.eye(3) * 6.0
    return {
        "am1_rs": am1_rs,
        "np": np,
        "Z": [8, 1, 1],
        "xyz": WATER,
        "numbers": [8, 1, 1],
        "positions": WATER,
        "cell": cell,
        "pbc": [True, True, True],
        "atoms": Atoms("OH2", positions=WATER),
    }


@pytest.mark.parametrize("document", [d for d in DOCUMENTS if blocks(d)])
def test_the_python_blocks_of_a_document_run(document, tmp_path):
    pytest.importorskip("ase")
    names = surroundings()
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        for line, code in blocks(document):
            code = code.replace("positions=...", "positions=xyz")
            with warnings.catch_warnings():
                warnings.simplefilter("error", SyntaxWarning)
                try:
                    exec(compile(code, f"{document}:{line}", "exec"), names)
                except Exception as e:
                    pytest.fail(f"{document}:{line}: {type(e).__name__}: {e}\n{code}")
    finally:
        os.chdir(here)
