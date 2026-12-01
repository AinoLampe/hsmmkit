"""Regenerate `docs/generated/families.md` from the component registry (E17-T01).

`uv run python scripts/gen_families_table.py [--check]`. The table lists every registered emission and
duration family with the capabilities the estimators discover (closed-form M-step, conjugate prior), the
observation support and whether the family scales with the step size.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import hsmmkit  # noqa: F401  (imports the components so that they register)
from hsmmkit.model.emission.base import BaseEmission
from hsmmkit.plugins import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "generated" / "families.md"

INTRO = """# Families (generated)

Generated from the registry by `scripts/gen_families_table.py`; do not edit. Run
`uv run python scripts/gen_families_table.py` to refresh it (CI checks that it is current).
The capability columns say what the estimators can use: a family without a closed-form M-step is estimated by
numerical M-steps (ECM) or by MAP; without a conjugate prior it is not available to VB and blocked Gibbs.
"""


    """The core entries of `kind`: the page must not depend on the plug-ins installed where it is made."""
    """The core entries of `kind`: the page must not depend on the plug-ins installed where it is generated."""
    return [e for e in REGISTRY.entries(kind) if e.provenance == "hsmmkit.core"]  # type: ignore[arg-type]


def _yes(flag: bool) -> str:
    return "yes" if flag else "-"


def _emission_rows() -> list[str]:
    rows = [
        "| Name | Class | Support | M-step | Conjugate prior | Scales with `dt` | Provenance |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in _core("emission"):
        cls = entry.obj
        m_step = _yes(getattr(cls, "m_step", BaseEmission.m_step) is not BaseEmission.m_step)
        conj = _yes(
            getattr(cls, "conjugate_prior", BaseEmission.conjugate_prior) is not BaseEmission.conjugate_prior
        )
        support = getattr(cls, "support", None) or "per block"
        scale = getattr(cls, "scale_by_dt", None)
        scale_txt = "-" if scale is None else _yes(bool(scale))
        rows.append(
            f"| `{entry.name}` | `{cls.__name__}` | {support} | {m_step} | {conj} | {scale_txt} "
            f"| {entry.provenance} |"
        )
    return rows


NOTE = (
    "`product` and `mixture` have a capability when every block / component has it; `student_t` is estimated "
    "by MAP or numerical M-steps."
)


def _duration_rows() -> list[str]:
    rows = [
        "| Name | Class | Representation | Explicit engine | Provenance |",
        "|---|---|---|---|---|",
    ]
    for entry in _core("duration"):
        cls = entry.obj
        representation = getattr(cls, "representation", "explicit")
        supports = getattr(cls, "supports_explicit", True)
        rows.append(
            f"| `{entry.name}` | `{cls.__name__}` | {representation} | {_yes(bool(supports))} "
            f"| {entry.provenance} |"
        )
    return rows


def render() -> str:
    """The full Markdown page."""
    parts = [
        INTRO,
        "## Emission families\n",
        *_emission_rows(),
        "",
        NOTE,
        "",
        "## Duration families\n",
        *_duration_rows(),
    ]
    return "\n".join(parts).rstrip() + "\n"


def main(argv: list[str]) -> int:
    """Write the page, or with `--check` compare it with the committed file."""
    text = render()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8").replace("\r\n", "\n") if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET} is stale; run `uv run python scripts/gen_families_table.py`", file=sys.stderr)
            return 1
        return 0
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
