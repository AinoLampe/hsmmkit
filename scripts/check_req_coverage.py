"""Check that every Part II requirement ID is referenced from at least one documentation page (E17-T01).

`uv run python scripts/check_req_coverage.py`. The IDs are read from the requirement tables of
`spec/concept/extensions.md` (rows starting `| FR-...` or `| NFR-...`); a page references an ID with an HTML
comment `<!-- Implements: FR-G01, ... -->` or a visible "Implements" note. Exit code 1 lists the missing IDs.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONCEPT = ROOT / "spec" / "concept" / "extensions.md"
DOCS = ROOT / "docs"
_ROW = re.compile(r"^\|\s*((?:N?FR)-[A-Z]*\d+)\s*\|", re.MULTILINE)
_ID = re.compile(r"\b(?:N?FR)-[A-Z]*\d+\b")


def required_ids() -> list[str]:
    """The Part II requirement IDs of the concept's tables, sorted."""
    return sorted(set(_ROW.findall(CONCEPT.read_text(encoding="utf-8"))))


def documented_ids() -> dict[str, list[str]]:
    """ID -> pages (relative to `docs/`) that mention it."""
    found: dict[str, list[str]] = {}
    for page in sorted(DOCS.rglob("*.md")):
        for rid in set(_ID.findall(page.read_text(encoding="utf-8"))):
            found.setdefault(rid, []).append(str(page.relative_to(DOCS)))
    return found


def missing_ids() -> list[str]:
    """Requirement IDs that no page mentions."""
    documented = documented_ids()
    return [rid for rid in required_ids() if rid not in documented]


def main() -> int:
    """Print the missing IDs; the exit code is 1 when there are any."""
    missing = missing_ids()
    if missing:
        print("requirement IDs without a documentation page: " + ", ".join(missing), file=sys.stderr)
        return 1
    print(f"all {len(required_ids())} requirement IDs are referenced from the documentation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
