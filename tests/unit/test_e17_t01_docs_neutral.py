"""E17-T01 AC4: the neutral-name scanner passes on the core guide and the math pages."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.helpers import neutral_names as nn

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ("docs/guide/core", "docs/math")
# "symbol" is a mathematical word in the "Symbols and code names" tables, not a market symbol.
_NOT_FINANCE = {"symbol"}
_LITERAL_252 = re.compile(r"(?<![0-9.])252(?![0-9])")


def _pages() -> list[Path]:
    return sorted(p for base in SCOPE for p in (ROOT / base).rglob("*.md"))


def test_e17_t01_docs_scope_is_not_empty() -> None:
    """The scan covers the core guide and the math pages."""
    names = {p.relative_to(ROOT).as_posix() for p in _pages()}
    assert "docs/math/clocks.md" in names
    assert "docs/guide/core/families.md" in names
    assert len(names) > 25


@pytest.mark.parametrize("page", _pages(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_e17_t01_no_finance_terms_in_core_docs(page: Path) -> None:
    """No finance term (neutral-name list) and no literal `252` in the core guide or the math pages."""
    hits = []
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        terms = [t for t in nn._terms_in_text(line) if t not in _NOT_FINANCE]
        if _LITERAL_252.search(line):
            terms.append("252")
        hits += [f"{page.name}:{number}:{term}" for term in terms]
    assert not hits, hits
