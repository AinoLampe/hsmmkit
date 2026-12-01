"""`hsmmkit new-family`: generate a plug-in package from `templates/family-plugin/` (E16-T04).

The template tree ships as package data. It is rendered with plain `{{variable}}` substitution
(`name`, `pkg`, `Class`, `kind`; no template engine dependency, ADR-0017): files end in `.tmpl`, the directory
`__pkg__` becomes the package directory. The result is an installable package (entry point included) whose
contract tests pass as generated.
"""

from __future__ import annotations

import keyword
import re
from importlib import resources
from pathlib import Path

from hsmmkit.utils.errors import ConfigError

__all__ = ["KINDS", "new_family"]

KINDS = ("emission", "duration")
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


def _render(text: str, variables: dict[str, str]) -> str:
    for key, value in variables.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _copy_tree(root: object, target: Path, variables: dict[str, str]) -> list[Path]:
    written: list[Path] = []
    for item in root.iterdir():  # type: ignore[attr-defined]
        if item.is_dir():
            sub = target / item.name.replace("__pkg__", variables["pkg"])
            written += _copy_tree(item, sub, variables)
        elif item.name.endswith(".tmpl"):
            sub = target / item.name[: -len(".tmpl")]
            sub.parent.mkdir(parents=True, exist_ok=True)
            sub.write_text(_render(item.read_text(encoding="utf-8"), variables), encoding="utf-8")
            written.append(sub)
    return written


def new_family(name: str, *, kind: str = "emission", directory: Path | None = None) -> Path:
    """Write the plug-in package `hsmmkit-<name>` and return its directory.

    Args:
        name: the component name (`^[a-z][a-z0-9_]*$`), also the config name and the entry-point name.
        kind: `"emission"` or `"duration"`.
        directory: parent of the new package directory (default: the current directory).

    Raises:
        ConfigError: invalid name or kind, or the target directory already exists.
    """
    if kind not in KINDS:
        raise ConfigError(f"unknown kind {kind!r}; kinds: {', '.join(KINDS)}", path="kind")
    if not _NAME.match(name) or keyword.iskeyword(name):
        raise ConfigError(f"invalid family name {name!r}: use lowercase letters, digits and `_`", path="name")
    from hsmmkit.plugins import REGISTRY

    if REGISTRY.has(kind, name):  # type: ignore[arg-type]
        raise ConfigError(f"{kind} '{name}' is already registered: choose another name", path="name")
    target = (directory or Path.cwd()) / f"hsmmkit-{name.replace('_', '-')}"
    if target.exists():
        raise ConfigError(f"{target} already exists", path="dir")
    variables = {
        "name": name,
        "pkg": f"hsmmkit_{name}",
        "Class": "".join(part.capitalize() for part in name.split("_")) + "Family",
        "kind": kind,
    }
    root = resources.files("hsmmkit").joinpath("templates", "family-plugin")
    _copy_tree(root.joinpath("common"), target, variables)
    pkg_dir = target / "src" / variables["pkg"]
    for item in root.joinpath(kind).iterdir():
        if item.name.endswith(".tmpl"):
            out_name = item.name[: -len(".tmpl")]
            dest = pkg_dir / ("tests" if out_name.startswith("test_") else "") / out_name
            dest.write_text(_render(item.read_text(encoding="utf-8"), variables), encoding="utf-8")
    return target
