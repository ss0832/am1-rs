# SPDX-License-Identifier: GPL-3.0-or-later
"""``am1_rs.native`` against the compiled extension: names, defaults, types, and what is refused.

Two things went wrong here before and neither could be seen in a result: a wrapper that accepted
a keyword and did not pass it on, and input that was quietly turned into something else (a
transposed array of positions, ``kpts=(0, 0, 0)``, a charge of NaN).
"""

import ast
import inspect
import multiprocessing
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import am1_rs
from am1_rs import _native, native

FUNCTIONS = sorted(
    name
    for name, f in vars(_native).items()
    if callable(f) and not name.startswith("_") and name not in ("constants", "cli")
)
Z = [8, 1, 1]
X = [[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]]
CUBE = np.eye(3) * 8.0
CELL = dict(cell=CUBE, pbc=True)


def signatures():
    for name in FUNCTIONS:
        yield (
            name,
            inspect.signature(getattr(_native, name)).parameters,
            inspect.signature(getattr(native, name)).parameters,
        )


def test_every_function_is_wrapped_and_exported():
    for name in [*FUNCTIONS, "constants", "polarization_difference"]:
        assert getattr(am1_rs, name) is getattr(native, name)
        assert name in am1_rs.__all__


def test_the_wrappers_have_the_parameters_of_the_extension():
    for name, ext, wrapper in signatures():
        assert [p for p in ext if p != "advanced"] == sorted(
            (p for p in wrapper if p != "settings"), key=list(ext).index
        ), name
        for p, q in ext.items():
            # An `Ellipsis` is a default the extension cannot spell in its signature.
            if p == "advanced" or q.default is ... or (name, p) == ("phonons", "supercell"):
                continue
            assert wrapper[p].default == q.default, (name, p)


def test_the_wrappers_pass_everything_on(monkeypatch):
    """Call each wrapper with a value of its own for every parameter and look at what arrives."""
    seen = {}

    class Recorder:
        def __getattr__(self, name):
            real = inspect.signature(getattr(_native, name))

            def record(*args, **kwargs):
                seen.update(real.bind(*args, **kwargs).arguments)
                return {"reference_stable": True}

            return record

    monkeypatch.setattr(native, "_native", Recorder())
    special = {
        "numbers": Z,
        "positions": X,
        "cell": CUBE.tolist(),
        "pbc": [True, False, True],
        "kpts": (3, 4, 5),
        "supercell": (2, 1, 3),
        "direction": (0.25, 0.5, 1.0),
        "q": [0.125, 0.25, 0.5],
        "field": [0.01, 0.02, 0.03],
        "electric_field": [0.04, 0.05, 0.06],
        "q_points": [[0.5, 0.0, 0.25]],
    }
    for name, ext, _ in signatures():
        given = {}
        for i, (p, q) in enumerate(ext.items()):
            if p == "advanced":
                continue
            if p in special:
                given[p] = special[p]
            elif isinstance(q.default, bool):
                given[p] = not q.default
            elif isinstance(q.default, str):
                given[p] = f"text {i}"
            else:
                given[p] = 1000 + i
        seen.clear()
        getattr(native, name)(**given, something_else=7)
        assert seen.pop("advanced") == {"something_else": 7}, name
        assert seen == given, name


def test_the_type_stub_is_the_extension():
    stub = Path(native.__file__).with_name("_native.pyi")
    tree = ast.parse(stub.read_text(encoding="utf-8"))
    declared = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    assert set(declared) == {*FUNCTIONS, "constants", "cli"}
    for name, ext, _ in signatures():
        args = declared[name].args
        named = [p for p in ext if p != "advanced"]
        assert [a.arg for a in args.args] == named, name
        assert (args.kwarg.arg if args.kwarg else None) == "advanced", name
        given = [None] * (len(named) - len(args.defaults)) + [
            ast.literal_eval(d) for d in args.defaults
        ]
        expected = [None if q.default is q.empty else q.default for q in ext.values()]
        assert given == expected[: len(given)], name


@pytest.mark.parametrize(
    "f, args, kwargs",
    [
        # One of these returned +145 eV, "converged": the molecule with no electrons.
        ("single_point", (Z, X), dict(charge=float("nan"))),
        ("divide_conquer", (Z, X), dict(charge=float("nan"))),
        ("pbc_point", (Z, X), dict(charge=float("nan"), **CELL)),
        ("divide_conquer", (Z, X), dict(buffer_radius=float("nan"))),
        ("divide_conquer", (Z, X), dict(smearing_ev=float("nan"))),
        ("divide_conquer", (Z, X), dict(smearing_ev=-1.0)),
        # More electrons, or unpaired ones, than there are orbitals for. This was a panic.
        ("single_point", (Z, X), dict(multiplicity=9)),
        ("single_point", ([1], [[0, 0, 0]]), dict(charge=-2.0, multiplicity=2)),
        ("single_point", (Z, X), dict(charge=-100.0)),
        ("single_point", (Z, X), dict(multiplicity=0)),
        ("pbc_point", (Z, X), dict(multiplicity=0, **CELL)),
        ("single_point", (Z, X), dict(charge=0.5)),
        ("single_point", (Z, X), dict(e_tol=float("nan"))),
        ("single_point", (Z, X), dict(e_tol=-1.0)),
        ("single_point", (Z, X), dict(electric_field=[0, 0])),
        ("single_point", (Z, X), dict(electric_field=[0, 0, float("inf")])),
        # The wrong molecule, without a word: 6.99 was carbon, and (3, N) was (N, 3).
        ("single_point", ([6.99, 1], [[0, 0, 0], [1.1, 0, 0]]), {}),
        ("single_point", ([0], [[0, 0, 0]]), {}),
        ("single_point", ([6, 1, 1, 1, 1], np.arange(15.0).reshape(3, 5)), {}),
        ("single_point", (Z, [[0, 0, float("nan")], *X[1:]]), {}),
        ("single_point", ([1, 1], [[0, 0, 0], [0, 0, 0]]), {}),
        ("pbc_point", ([1, 1], [[0, 0, 0], [8, 0, 0]]), CELL),
        ("pbc_point", (Z, X), dict(kpts=(0, 0, 0), **CELL)),
        ("pbc_point", (Z, X), dict(kpts=(1.9, 1, 1), **CELL)),
        ("pbc_point", (Z, X), dict(kpts=(1, 1), **CELL)),
        ("pbc_point", (Z, X), dict(smearing_ev=-1.0, **CELL)),
        ("pbc_point", (Z, X), dict(realspace_cutoff=0.0, **CELL)),
        ("pbc_point", (Z, X), dict(exchange_cutoff=-1.0, **CELL)),
        ("pbc_point", (Z, X), dict(mixing=-1.0, **CELL)),
        ("pbc_point", (Z, X), dict(e_tol=float("inf"), p_tol=float("inf"), **CELL)),
        ("pbc_point", (Z, X), dict(cell=CUBE * float("nan"), pbc=True)),
        ("pbc_point", (Z, X), dict(cell=[8, 8, 8], pbc=True)),
        ("frequencies", (Z, X), dict(cphf_tol=float("inf"))),
        ("frequencies", (Z, X), dict(cphf_tol=float("nan"))),
        ("phonons", (Z, X), dict(supercell=(0, 1, 1), **CELL)),
        ("phonons", (Z, X), dict(supercell=(2, 2, 2), cell=CUBE, pbc=[1, 0, 0])),
        ("phonons", (Z, X), dict(q_points=np.zeros((3, 4)), **CELL)),
        ("dfpt", (Z, X), dict(q_points=np.zeros((3, 4)), **CELL)),
    ],
)
def test_input_that_means_nothing_is_refused(f, args, kwargs):
    with pytest.raises(ValueError):
        getattr(native, f)(*args, **kwargs)


def test_a_setting_there_is_not_is_refused_and_the_others_are_named():
    with pytest.raises(TypeError, match="max_iterations.*max_scf"):
        native.single_point(Z, X, max_iterations=5)
    with pytest.raises(TypeError, match="limit_exchange_to_mesh"):
        native.pbc_point(Z, X, CUBE, True, multipole_cutoff=5.0)
    with pytest.raises(TypeError):
        native.single_point(Z, X, multiplicity=1.9)


def test_the_further_settings_reach_the_calculation():
    with pytest.raises(ValueError, match="after 2 iterations"):
        native.single_point(Z, X, max_scf=2)
    assert native.optimize(Z, X, max_iter=1)["termination"] != "converged"
    # The unlimited exchange of a cell this small is wrong by tens of eV; that it can still be
    # asked for shows that the switch gets there.
    limited = native.pbc_point(Z, X, CUBE, True)["energy_ev"]
    unlimited = native.pbc_point(Z, X, CUBE, True, limit_exchange_to_mesh=False)["energy_ev"]
    molecule = native.single_point(Z, X)["energy_ev"]
    assert abs(limited - molecule) < 0.1
    assert unlimited < molecule - 1.0


def test_results_say_whether_the_state_is_a_minimum():
    assert native.single_point(Z, X)["stable"] is True
    assert native.single_point(Z, X, check_stability=False)["stable"] is None
    assert native.pbc_point(Z, X, CUBE, True)["stable"] is True


def test_far_apart_fragments_are_two_molecules():
    """The overlap integrals overflowed beyond 400 angstrom and the SCF "diverged"."""
    one = native.single_point(Z, X)["energy_ev"]
    for distance in (100.0, 500.0, 5000.0):
        both = X + (np.asarray(X) + [distance, 0.0, 0.0]).tolist()
        pair = native.single_point(Z + Z, both)["energy_ev"]
        assert pair == pytest.approx(2 * one, abs=1e-4)


def test_polarization_difference_takes_the_nearest_branch():
    quantum = [[0.5, 0.0, 0.0], [0.1, 0.4, 0.0], [0.0, 0.0, 0.3]]
    before = dict(polarization=[0.01, 0.02, 0.03], quantum=quantum)
    moved = np.array([0.02, -0.01, 0.005])
    for n in ([0, 0, 0], [1, -2, 0], [3, 1, -1]):
        after = np.asarray(before["polarization"]) + moved + np.asarray(n) @ np.asarray(quantum)
        got = native.polarization_difference(before, dict(polarization=after, quantum=quantum))
        assert got == pytest.approx(moved, abs=1e-12)


@pytest.mark.skipif(sys.platform == "win32", reason="there is no fork on Windows")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_can_calculate():
    """The child has the memory of the parent's thread pool and none of its threads."""
    here = native.gradient(Z, X)["energy_ev"]
    with multiprocessing.get_context("fork").Pool(2) as pool:
        jobs = [pool.apply_async(native.gradient, (Z, X)) for _ in range(4)]
        assert [job.get(timeout=60)["energy_ev"] for job in jobs] == [here] * 4


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT cannot be sent to one process")
def test_ctrl_c_stops_a_calculation():
    # A shell that starts the tests in the background has them, and their children, ignore SIGINT.
    script = """
import signal
import numpy as np
from am1_rs import native
signal.signal(signal.SIGINT, signal.default_int_handler)
water = np.array([[0, 0, 0], [0.9584, 0, 0], [-0.24, 0.9278, 0]])
x = np.concatenate([water + [3.2 * i, 3.2 * j, 3.2 * k]
                    for i in range(5) for j in range(5) for k in range(4)])
print("started", flush=True)
try:
    native.hessian([8, 1, 1] * 100, x)
except KeyboardInterrupt:
    print("interrupted", flush=True)
"""
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline() == "started\n"
        time.sleep(1.0)
        start = time.monotonic()
        child.send_signal(signal.SIGINT)
        assert child.stdout.readline() == "interrupted\n"
        assert time.monotonic() - start < 20.0
    finally:
        child.kill()
        child.wait()


HF_CELL = ([9, 1], [[0.0, 0.0, 0.0], [0.93, 0.0, 0.0]], [[4, 0, 0], [0, 4, 0], [0, 0, 3.2]])


def test_phonons_honour_the_tolerance_of_their_response():
    """It was accepted and never read."""
    q = [[0.5, 0.0, 0.0]]
    f = [
        am1_rs.phonons(*HF_CELL, True, q_points=q, supercell=(2, 1, 1), cphf_tol=tol)["frequencies_cm"][0]
        for tol in (1e-8, 1e-10, 1e2)
    ]
    assert np.allclose(f[0], f[1], atol=1e-2)
    assert np.abs(np.subtract(f[0], f[2])).max() > 1.0


@pytest.mark.parametrize(
    "f, setting",
    [
        ("phonons", "mixing"),
        ("phonons", "diis_history"),
        ("pbc_point", "cphf_tol"),
        ("pbc_optimize", "cphf_max_iter"),
        ("dfpt", "cphf_tol"),
    ],
)
def test_a_setting_that_a_periodic_function_would_ignore_is_refused(f, setting):
    extra = {"q_points": [[0, 0, 0]]} if f in ("phonons", "dfpt") else {}
    with pytest.raises(TypeError, match=setting):
        getattr(am1_rs, f)(*HF_CELL, True, **extra, **{setting: 1})


@pytest.mark.parametrize("pbc", ["none", "x", "FFF", ["T", "F", "F"], [2, 0, 0], [0.5, 0, 0]])
def test_pbc_is_three_flags_and_not_text(pbc):
    with pytest.raises((TypeError, ValueError), match="pbc"):
        am1_rs.pbc_point(*HF_CELL, pbc=pbc)


def test_pbc_takes_flags_of_any_kind():
    want = am1_rs.pbc_point(*HF_CELL, pbc=[True, False, False])["energy_ev"]
    for pbc in ([1, 0, 0], np.array([True, False, False]), np.array([1, 0, 0], dtype=np.int8)):
        assert am1_rs.pbc_point(*HF_CELL, pbc=pbc)["energy_ev"] == want


def test_numbers_that_would_lose_a_part_are_refused():
    x = np.array(X, dtype=float)
    with pytest.raises((TypeError, ValueError)):
        am1_rs.single_point(Z, np.ma.masked_array(x, x > 0.5))
    with pytest.raises((TypeError, ValueError)):
        am1_rs.single_point(Z, x + 0.1j)


@pytest.mark.parametrize("gtol", [0.0, -1.0, float("nan"), float("inf")])
def test_a_convergence_criterion_that_cannot_be_met_is_refused(gtol):
    with pytest.raises(ValueError, match="gtol|gradient|force"):
        am1_rs.optimize(Z, X, gtol=gtol)


def test_counts_that_make_no_sense_are_value_errors():
    h2 = ([1, 1], [[0, 0, 0], [0, 0, 0.74]])
    for call in (
        lambda: native.single_point(*h2, multiplicity=-1),
        lambda: native.single_point(*h2, max_scf=-1),
        lambda: native.pbc_point(*h2, np.eye(3) * 6, True, kpts=(10**7,) * 3),
        lambda: native.phonons(*h2, np.eye(3) * 6, True, supercell=(10**9, 1, 1)),
        lambda: native.pbc_point(*h2, np.eye(3) * 1e300, True),
    ):
        with pytest.raises(ValueError):
            call()


def test_settings_that_would_do_nothing_are_refused():
    h2 = ([1, 1], [[0, 0, 0], [0, 0, 0.74]])
    for call in (
        lambda: native.molden(*h2, basis="sto", primitives=3),
        lambda: native.divide_conquer(*h2, opt_max_iter=5),
        lambda: native.divide_conquer(*h2, opt_gtol=1e-4),
        lambda: native.divide_conquer(*h2, realspace_cutoff=-5),
        lambda: native.divide_conquer(*h2, realspace_cutoff=30.0),
        lambda: native.divide_conquer(*h2, exchange_cutoff=15.0),
        lambda: native.pbc_optimize(*HF_CELL, True, stress_tol=1e-6),
    ):
        with pytest.raises(ValueError):
            call()
    assert native.molden(*h2, primitives=3)


def test_a_count_that_makes_no_sense_is_named():
    with pytest.raises(ValueError, match="max_scf"):
        native.single_point([1, 1], [[0, 0, 0], [0, 0, 0.74]], max_scf=-1)


WATER_SLAB = (Z, X, np.diag([6.0, 6.0, 20.0]), [True, True, False])


@pytest.mark.parametrize("f", ["pbc_point", "born_charges", "polarizability", "pbc_hessian", "dfpt"])
def test_every_result_of_a_charged_cell_says_so(f):
    extra = {"q_points": [[0, 0, 0]]} if f == "dfpt" else {}
    hydroxide = ([8, 1], [[0, 0, 0], [0.96, 0, 0]], *WATER_SLAB[2:])
    settings = dict(kpts=(1, 1, 1), **extra)
    charged = getattr(native, f)(*hydroxide, charge=-1, **settings)
    assert "net charge of -1" in charged["charged_cell_warning"]
    assert getattr(native, f)(*WATER_SLAB, **settings)["charged_cell_warning"] is None


def test_divide_and_conquer_says_so_as_well():
    numbers, positions, cell, pbc = WATER_SLAB
    settings = dict(cell=cell, pbc=pbc, forces=False)
    r = native.divide_conquer(numbers, positions, charge=1, multiplicity=2, **settings)
    assert "net charge of +1" in r["charged_cell_warning"]
    assert native.divide_conquer(numbers, positions, **settings)["charged_cell_warning"] is None


def test_phonons_of_an_open_shell_are_sent_to_dfpt():
    with pytest.raises(ValueError, match="dfpt"):
        am1_rs.phonons(*HF_CELL, True, supercell=(2, 1, 1), multiplicity=3)
