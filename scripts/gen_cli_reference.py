"""Regenerate `docs/generated/cli.md` from the Typer app (E17-T01).

`uv run python scripts/gen_cli_reference.py [--check]`. One section per command (and sub-command) with its
help text, arguments and options.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import typer.main

from hsmmkit.cli.app import app

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "generated" / "cli.md"

_SKIP = {"help", "install_completion", "show_completion"}  # depend on the Typer version

INTRO = """# Command line reference (generated)

Generated from the Typer application by `scripts/gen_cli_reference.py`; do not edit. Run
`uv run python scripts/gen_cli_reference.py` to refresh it (CI checks that it is current).
Global options go before the command: `hsmmkit [OPTIONS] COMMAND [ARGS]`.
Exit codes: 0 ok, 1 unexpected, 2 configuration, 3 data or constraint, 4 numerical.
"""


def _param_row(param: Any) -> str:  # noqa: ANN401  (typer bundles its own click classes)
    kind = str(getattr(param, "param_type_name", "option"))
    if kind == "option":
        names = ", ".join(f"`{n}`" for n in [*param.opts, *param.secondary_opts])
    else:
        names = f"`{param.human_readable_name.upper()}`"
    default = "" if param.default in (None, (), False) and kind == "argument" else f"`{param.default}`"
    if getattr(param, "required", False):
        default = "required"
    help_text = (getattr(param, "help", None) or "").replace("|", "\\|").replace("\n", " ")
    return f"| {names} | {kind} | {default} | {help_text} |"


def _section(path: str, command: Any, depth: int) -> list[str]:  # noqa: ANN401
    lines = [f"{'#' * depth} `{path}`", ""]
    help_text = (command.help or "").strip()
    if help_text:
        lines += [help_text.split("\n\n")[0].replace("\n", " "), ""]
    params = [p for p in command.params if p.name not in _SKIP]
    if params:
        lines += ["| Name | Kind | Default | Help |", "|---|---|---|---|", *map(_param_row, params), ""]
    if hasattr(command, "commands"):
        for name in sorted(command.commands):
            lines += _section(f"{path} {name}", command.commands[name], depth + 1)
    return lines


def render() -> str:
    """The full Markdown page."""
    root = typer.main.get_command(app)
    lines = [INTRO.rstrip(), ""]
    lines += ["## Global options", ""]
    params = [p for p in root.params if p.name not in _SKIP]
    lines += ["| Name | Kind | Default | Help |", "|---|---|---|---|", *map(_param_row, params), ""]
    lines += ["## Commands", ""]
    for name in sorted(root.commands):
        lines += _section(f"hsmmkit {name}", root.commands[name], 3)
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str]) -> int:
    """Write the page, or with `--check` compare it with the committed file."""
    text = render()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8").replace("\r\n", "\n") if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET} is stale; run `uv run python scripts/gen_cli_reference.py`", file=sys.stderr)
            return 1
        return 0
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
