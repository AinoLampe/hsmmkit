"""E17-T01 AC2/AC3: generated pages are current and every Part II requirement ID is documented."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script", ["gen_config_reference", "gen_families_table", "gen_cli_reference"])
def test_e17_t01_generated_pages_are_not_stale(script: str) -> None:
    """`scripts/<script>.py --check` exits 0 on the committed generated page (the CI diff check)."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_e17_t01_families_table_lists_every_registered_family() -> None:
    """The generated table has a row for each registered emission and duration family."""
    from hsmmkit.plugins import REGISTRY

    text = (ROOT / "docs" / "generated" / "families.md").read_text(encoding="utf-8")
    for kind in ("emission", "duration"):
        for name in REGISTRY.names(kind):  # type: ignore[arg-type]
            assert f"| `{name}` |" in text, (kind, name)


def test_e17_t01_cli_reference_lists_every_command() -> None:
    """The generated CLI page has a section for each command of the app."""
    from hsmmkit.cli.app import app

    text = (ROOT / "docs" / "generated" / "cli.md").read_text(encoding="utf-8")
    for command in app.registered_commands:
        assert f"### `hsmmkit {command.name}`" in text, command.name


def test_e17_t01_every_requirement_id_is_referenced() -> None:
    """AC2: `scripts/check_req_coverage.py` exits 0 (every Part II FR/NFR ID appears on a page)."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_req_coverage.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_e17_t01_requirement_script_reads_the_concept_tables() -> None:
    """The ID list is not empty and contains both families of IDs (FR-... and NFR-...)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_req_coverage as script
    finally:
        sys.path.pop(0)
    ids = script.required_ids()
    assert "FR-G01" in ids
    assert "NFR-18" in ids
    assert len(ids) >= 60
