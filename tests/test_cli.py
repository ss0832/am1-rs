# SPDX-License-Identifier: GPL-3.0-or-later
"""``am1-rs`` as ``pip install`` leaves it on the path, run as a process.

The command line is written in Rust and tested in ``tests/cli.rs``; what is left to go wrong on
this side is the way in and the way out: the entry point, the arguments, the encoding of the
streams, the exit status.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import sysconfig

import pytest

pytest.importorskip("am1_rs")

from am1_rs.__main__ import main  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
WATER = """3
water
O  0.0000  0.0000  0.0000
H  0.9584  0.0000  0.0000
H -0.2400  0.9278  0.0000
"""


@pytest.fixture
def water(tmp_path) -> str:
    path = tmp_path / "water.xyz"
    path.write_text(WATER, encoding="utf-8")
    return str(path)


def _run(args: list[str], io_encoding: str | None = None) -> subprocess.CompletedProcess:
    """Run a command and decode its output, which is ASCII but for the paths in it.

    ``PYTHONIOENCODING`` is *removed* from the child's environment unless a test asks for one. It
    was once set on the development machine, which hid that ``am1-rs energy`` died half-way
    through its output on any ordinary cp932 or ``C``-locale machine.
    """
    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)
    if io_encoding is not None:
        env["PYTHONIOENCODING"] = io_encoding
    return subprocess.run(
        args, capture_output=True, text=True, encoding=io_encoding or "utf-8", env=env
    )


MODULE = [sys.executable, "-m", "am1_rs"]


def console_script() -> pathlib.Path | None:
    """The `am1-rs` executable `pip install` puts on PATH, if this env has one.

    This is a *different* entry point from `python -m am1_rs`: pip generates a launcher that
    imports `am1_rs.__main__:main` per `[project.scripts]` in pyproject.toml. Exercising it is
    the only way to check that what a user gets from `pip install am1-rs-python` actually runs —
    the module form can work while the packaged script is missing or misdeclared.
    """
    # `sysconfig` knows where this interpreter installs scripts; guessing does not. A venv puts
    # them beside `python.exe`, a system Python on Windows puts them in a sibling `Scripts/`, and
    # a `pip install --user` puts them somewhere else again. Miss any of those and this test
    # skips exactly where it matters — which it did, silently, until the user scheme was added.
    schemes = {sysconfig.get_default_scheme()}
    try:
        schemes.add(sysconfig.get_preferred_scheme("user"))
    except (AttributeError, KeyError, OSError):
        pass
    candidates = []
    for scheme in schemes:
        try:
            path = sysconfig.get_path("scripts", scheme)
        except (KeyError, OSError):
            continue
        if path:
            candidates.append(pathlib.Path(path))
    exe = pathlib.Path(sys.executable).parent
    candidates += [exe, exe / "Scripts", exe / "bin"]
    for directory in candidates:
        for name in ("am1-rs.exe", "am1-rs"):
            candidate = directory / name
            if candidate.exists():
                return candidate
    return None


def rust_cli() -> pathlib.Path | None:
    """The newest `am1_rs_cli` cargo built, if it is no older than the sources."""
    roots = [ROOT / "target"]
    if os.environ.get("CARGO_TARGET_DIR"):
        roots.insert(0, pathlib.Path(os.environ["CARGO_TARGET_DIR"]))
    built = [
        path
        for root in roots
        for profile in ("release", "fast", "debug")
        for path in (root / profile / "am1_rs_cli", root / profile / "am1_rs_cli.exe")
        if path.exists()
    ]
    if not built:
        return None
    newest = max(built, key=lambda p: p.stat().st_mtime)
    sources = [*(ROOT / "src").rglob("*.rs"), ROOT / "Cargo.toml"]
    if any(p.stat().st_mtime > newest.stat().st_mtime for p in sources if p.exists()):
        return None
    return newest


def test_energy_reports_the_heat_of_formation_mopac_gives(water) -> None:
    result = _run([*MODULE, "energy", water])
    assert result.returncode == 0, result.stderr
    line = next(l for l in result.stdout.splitlines() if "heat of formation" in l)
    assert float(line.split("(")[1].split()[0]) == pytest.approx(-59.22603, abs=2e-5)


def test_the_installed_command_is_the_module(water) -> None:
    script = console_script()
    if script is None:
        pytest.skip("no console script in this environment (pip install the wheel to test it)")
    theirs, ours = _run([str(script), "gradient", water]), _run([*MODULE, "gradient", water])
    assert theirs.returncode == ours.returncode == 0
    assert theirs.stdout == ours.stdout != ""


def test_it_is_the_binary_cargo_builds(water) -> None:
    binary = rust_cli()
    if binary is None:
        pytest.skip("the Rust command line has not been built (cargo build --bin am1_rs_cli)")
    for args in (["energy", water], ["ir", water], ["energy", water, "--kpts", "2", "2", "2"]):
        ours, theirs = _run([*MODULE, *args]), _run([str(binary), *args])
        assert (ours.returncode, ours.stdout, ours.stderr) == (
            theirs.returncode,
            theirs.stdout,
            theirs.stderr,
        )


@pytest.mark.parametrize("encoding", ["ascii", "cp932", "utf-8"])
def test_any_locale_can_print_it(water, encoding, tmp_path) -> None:
    result = _run([*MODULE, "energy", water], io_encoding=encoding)
    assert result.returncode == 0 and result.stdout.isascii(), result.stderr
    # A path may hold what the console cannot show.
    out = tmp_path / "\u6c34\u00e9.molden"
    result = _run([*MODULE, "molden", water, "--molden-output", str(out)], io_encoding=encoding)
    assert "Traceback" not in result.stderr, result.stderr
    assert out.read_text(encoding="utf-8").startswith("[Molden Format]")


def test_the_exit_status_reaches_the_shell(water, tmp_path) -> None:
    missing = _run([*MODULE, "energy", str(tmp_path / "no-such-file.xyz")])
    assert missing.returncode == 1 and missing.stdout == ""
    assert missing.stderr.startswith("error: ") and "no-such-file.xyz" in missing.stderr
    unfinished = _run([*MODULE, "optimize", water, "--max-steps", "1"])
    assert unfinished.returncode == 2 and "optimized geometry" in unfinished.stdout


def test_main_can_be_called(water, capsys) -> None:
    assert main(["energy", water]) == 0
    assert "heat of formation" in capsys.readouterr().out
    assert main(["energy"]) == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert main(["energy", "\udc80"]) == 1
    assert "UTF-8" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_a_closed_pipe_is_not_an_error(water) -> None:
    command = f"{sys.executable} -m am1_rs molden {water} | head -1"
    result = _run(["sh", "-c", command])
    assert result.stdout == "[Molden Format]\n" and result.stderr == ""
