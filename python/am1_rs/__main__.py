# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``am1-rs`` command, also ``python -m am1_rs``.

The command line itself is written once, in Rust (``src/cli.rs``), and is the one the crate's own
``am1_rs_cli`` binary runs. This passes it the arguments and prints what comes back.
``am1-rs --help`` lists the modes, the options and the exit statuses.
"""

from __future__ import annotations

import os
import sys
from typing import Sequence

from . import _native


def _write(stream, text: str) -> None:
    """Print ``text`` on a stream whose encoding may not have all of it: a path can hold anything."""
    if not text or stream is None:
        return
    try:
        stream.write(text)
    except UnicodeEncodeError:
        encoding = stream.encoding or "ascii"
        stream.write(text.encode(encoding, "backslashreplace").decode(encoding))
    stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line ``argv`` (default: this process's) and return the exit status."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        status, out, err = _native.cli("am1-rs", args)
    except UnicodeEncodeError as exc:  # an undecodable argument, which Python keeps as surrogates
        _write(sys.stderr, f"error: not UTF-8: {exc.object!r}\n")
        return 1
    except KeyboardInterrupt:
        return 130
    except RuntimeError as exc:  # a panic, which says where it was
        _write(sys.stderr, f"error: {exc}\n")
        return 1
    try:
        _write(sys.stdout, out)
        _write(sys.stderr, err)
    except BrokenPipeError:
        # `am1-rs ... | head`. Python flushes the stream once more on the way out.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except OSError as exc:
        _write(sys.stderr, f"error: cannot write the output: {exc}\n")
        return 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
