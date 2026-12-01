"""E16-T03: image smoke tests against the baselines in `tests/images/` (tolerance 10, `compare_images`)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
from matplotlib.testing.compare import compare_images

from tests.helpers import plot_cases

pytestmark = pytest.mark.plot

BASELINES = Path(__file__).resolve().parents[1] / "images"


def test_e16_t03_rendered_images_match_the_baselines(tmp_path: Path) -> None:
    """AC2: every image is within RMS 10 of its baseline (scripts/regen_plot_baselines.py)."""
    names = plot_cases.render_all(tmp_path / "new", tmp_path / "work")
    assert sorted(p.stem for p in BASELINES.glob("*.png")) == sorted(names)
    failures = []
    for name in names:
        msg = compare_images(str(BASELINES / f"{name}.png"), str(tmp_path / "new" / f"{name}.png"), tol=10)
        if msg:
            failures.append(msg)
    assert failures == []
