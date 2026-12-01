"""Regenerate the baseline images of `tests/unit/test_e16_t03_images.py` (E16-T03).

Run only after an intended change of a plot (or a matplotlib major upgrade) and review the diff of the PNGs:

    PYTHONPATH=. uv run python scripts/regen_plot_baselines.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from tests.helpers.plot_cases import render_all

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "tests" / "images"
    with tempfile.TemporaryDirectory() as tmp:
        names = render_all(target, Path(tmp))
    print(f"wrote {len(names)} baselines to {target}")
