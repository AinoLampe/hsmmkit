"""E17-T03 AC1: ADRs 0014-0021 and 0024-0027 exist, are accepted, and carry the required parts."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ADR_DIR = Path(__file__).resolve().parents[2] / "docs" / "adr"
PART_II = (
    "0014", "0015", "0016", "0017", "0018", "0019", "0020", "0021", "0024", "0025", "0026", "0027",
)  # fmt: skip
SECTIONS = ("Context", "Decision", "Consequences")  # "Decisions" also matches


def _adr(number: str) -> tuple[Path, str]:
    matches = list(ADR_DIR.glob(f"{number}-*.md"))
    assert len(matches) == 1, f"expected exactly one ADR file for {number}, found {matches}"
    return matches[0], matches[0].read_text(encoding="utf-8")


def _status(text: str) -> str:
    """The status text: a leading `Status:` line, or the body of a `## Status` section."""
    line = re.search(r"(?m)^Status:\s*(.+)$", text)
    if line:
        return line.group(1).lower()
    section = re.search(r"(?ms)^## Status\s*\n(.+?)(?=^## |\Z)", text)
    assert section, "no status line or `## Status` section"
    return section.group(1).lower()


@pytest.mark.parametrize("number", PART_II)
def test_e17_t03_part_ii_adrs_are_accepted_and_complete(number: str) -> None:
    """Accepted status, Context / Decision / Consequences sections and an `Implemented by` line of tickets."""
    path, text = _adr(number)
    assert text.startswith(f"# ADR-{number}"), path.name
    assert re.search(r"(?<!not )\baccepted\b", _status(text)), (path.name, _status(text))
    for section in SECTIONS:
        assert re.search(rf"(?m)^## {section}s?\b", text), (path.name, section)
    implemented = re.search(r"(?m)^Implemented by:\s*(.+)$", text)
    assert implemented, f"{path.name}: no `Implemented by` line"
    assert re.findall(r"E\d+-T\d+[ab]?", implemented.group(1)), path.name


def test_e17_t03_superseded_and_amended_markers_on_0012_and_0013() -> None:
    """ADR-0012 is superseded by 0014; ADR-0013 is amended by 0015."""
    assert "superseded by adr-0014" in _status(_adr("0012")[1])
    assert "amended by adr-0015" in _status(_adr("0013")[1])


def test_e17_t03_the_existing_e9_adrs_are_present() -> None:
    """0022 and 0023 (E9) are not part of this audit but must exist next to the Part II set."""
    for number in ("0022", "0023"):
        assert _adr(number)[0].is_file()


def test_e17_t03_index_and_nav_list_every_part_ii_adr() -> None:
    """The ADR index page and the site navigation name each number."""
    index = (ADR_DIR / "index.md").read_text(encoding="utf-8")
    nav = (ADR_DIR.parents[1] / "mkdocs.yml").read_text(encoding="utf-8")
    for number in PART_II:
        assert f"[{number}]" in index, number
        assert f"adr/{number}-" in nav, number
