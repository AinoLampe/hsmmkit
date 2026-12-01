"""Smoke check of an installed `hsmmkit` (E17-T02): lazy extras, entry point, quick selftest.

Run it with the interpreter of the environment under test (never from a source checkout):

    python tools/smoke_install.py [--extras plot,sklearn,xarray]

The checks are the ones of the import-time test (importing `hsmmkit` pulls no extra package) plus the
console script and `hsmmkit selftest --quick`. With `--extras` the named extras must be importable too.
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys

FORBIDDEN = ("matplotlib", "sklearn", "numpyro", "arviz", "xarray", "scipy")
EXTRA_MODULES = {"plot": "matplotlib", "sklearn": "sklearn", "xarray": "xarray", "bayes": "numpyro"}


def main(argv: list[str] | None = None) -> int:
    """Return 0 when every check passes, 1 otherwise (each failure is printed)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extras", default="", help="comma separated extras that must be importable")
    args = parser.parse_args(argv)
    failures: list[str] = []

    code = (
        "import sys, hsmmkit;"
        f"bad = [m for m in {FORBIDDEN!r} if m in sys.modules];"
        "print(hsmmkit.__version__ if hasattr(hsmmkit, '__version__') else 'unknown');"
        "sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    print("hsmmkit version:", done.stdout.strip() or "?")
    if done.returncode != 0:
        failures.append(f"`import hsmmkit` pulled an extra package: {done.stderr.strip() or done.stdout}")

    for extra in filter(None, args.extras.split(",")):
        module = EXTRA_MODULES.get(extra)
        if module is None:
            failures.append(f"unknown extra {extra!r}")
            continue
        try:
            importlib.import_module(module)
        except ImportError as exc:
            failures.append(f"extra {extra!r}: cannot import {module}: {exc}")

    script = shutil.which("hsmmkit")
    if script is None:
        failures.append("the console script `hsmmkit` is not on PATH")
    else:
        run = subprocess.run([script, "selftest", "--quick"], capture_output=True, text=True, check=False)
        print(run.stdout[-1500:])
        if run.returncode != 0:
            failures.append(f"`hsmmkit selftest --quick` exited with {run.returncode}: {run.stderr[-500:]}")

    for failure in failures:
        print("FAIL:", failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
