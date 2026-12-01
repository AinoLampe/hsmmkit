"""E16-T03: plotting helpers (marker `plot`): headless, no figure created for a passed axes, lazy import."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from hsmmkit import plot
from tests.helpers import plot_cases

pytestmark = pytest.mark.plot


@pytest.fixture(autouse=True)
def _close_figures() -> None:
    yield
    plt.close("all")


def _calls(tmp_path: Path) -> dict[str, object]:
    post, data = plot_cases.posterior(with_samples=True)
    fit = plot_cases.fit_like(tmp_path)
    fc = plot_cases.forecast()
    rng = np.random.default_rng(1)
    res = rng.normal(size=200)
    return {
        "observations": lambda ax: plot.regimes.observations(post, data, 0, ax),
        "probabilities": lambda ax: plot.regimes.probabilities(post, "filtered", ax),
        "segments": lambda ax: plot.regimes.segments(post, ax),
        "pmf": lambda ax: plot.durations.pmf(fit, ax=ax, d_max=60),
        "pmf_state": lambda ax: plot.durations.pmf(fit, 1, ax, d_max=60),
        "hazard": lambda ax: plot.durations.hazard(fit, ax=ax, d_max=60),
        "fan": lambda ax: plot.forecast.fan(fc, 0, None, ax),
        "pit": lambda ax: plot.diagnostics.pit(rng.uniform(size=300), ax),
        "qq": lambda ax: plot.diagnostics.qq(res, ax),
        "restarts": lambda ax: plot.diagnostics.restarts(fit, ax),
        "trace": lambda ax: plot.diagnostics.trace(fit, ax),
    }


def test_e16_t03_every_helper_draws_on_the_given_axes_and_creates_no_figure(tmp_path: Path) -> None:
    """AC1: returns the passed `Axes`, `plt.get_fignums()` unchanged."""
    calls = _calls(tmp_path)
    fig, ax = plt.subplots()
    before = plt.get_fignums()
    for name, call in calls.items():
        out = call(ax)  # type: ignore[operator]
        assert out is ax, name
        assert plt.get_fignums() == before, name
    assert len(ax.lines) + len(ax.patches) + len(ax.collections) > 0
    del fig


def test_e16_t03_without_axes_a_figure_is_created_and_axes_returned(tmp_path: Path) -> None:
    """AC1: `ax=None` creates exactly one figure per call, nothing is shown."""
    for name, call in _calls(tmp_path).items():
        before = len(plt.get_fignums())
        out = call(None)  # type: ignore[operator]
        assert isinstance(out, Axes), name
        assert len(plt.get_fignums()) == before + 1, name


def test_e16_t03_panel_returns_a_figure_and_no_global_rcparams_change(tmp_path: Path) -> None:
    """`panel` is the documented `Figure` exception; `rcParams` are untouched by every helper."""
    snapshot = dict(matplotlib.rcParams)
    post, _ = plot_cases.posterior()
    fit = plot_cases.fit_like(tmp_path)
    fig = plot.diagnostics.panel(fit, post, residuals=np.random.default_rng(0).normal(size=100))
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 4
    for call in _calls(tmp_path).values():
        call(None)  # type: ignore[operator]
    assert dict(matplotlib.rcParams) == snapshot


def test_e16_t03_palette_is_fixed_and_overridable() -> None:
    """Colours come from the documented 8-colour palette unless `colors=` is given."""
    post, _ = plot_cases.posterior()
    assert len(set(plot.PALETTE)) == 8
    ax = plot.regimes.probabilities(post)
    from matplotlib.colors import to_hex

    assert to_hex(ax.collections[0].get_facecolor()[0][:3]).lower() == plot.PALETTE[0].lower()
    ax2 = plot.regimes.probabilities(post, colors=["#ff0000", "#00ff00"])
    assert to_hex(ax2.collections[0].get_facecolor()[0][:3]).lower() == "#ff0000"


def test_e16_t03_input_errors(tmp_path: Path) -> None:
    """Unknown probability kind, quantile level not in the forecast, FitResult without data for the PIT."""
    post, _ = plot_cases.posterior()
    with pytest.raises(ValueError, match="kind"):
        plot.regimes.probabilities(post, "predicted")
    with pytest.raises(ValueError, match="levels"):
        plot.forecast.fan(plot_cases.forecast(), 0, [0.1, 0.9])
    with pytest.raises(ValueError, match="data="):
        plot.diagnostics.pit(plot_cases.fit_like(tmp_path))


def test_e16_t03_trace_without_iterations_notes_it(tmp_path: Path) -> None:
    """A MAP fit has no trace: the axes carry a note, nothing raises."""
    fit = plot_cases.fit_like(tmp_path, estimator="map")
    fit.diagnostics = {}
    ax = plot.diagnostics.trace(fit)
    assert any("no iteration trace" in t.get_text() for t in ax.texts)


def test_e16_t03_import_hsmmkit_and_plot_do_not_import_matplotlib() -> None:
    """AC3: neither `import hsmmkit` nor `import hsmmkit.plot` loads matplotlib."""
    code = (
        "import sys, hsmmkit, hsmmkit.plot;"
        "sys.exit(int(any(m.split('.')[0]=='matplotlib' for m in sys.modules)))"
    )
    assert subprocess.run([sys.executable, "-I", "-c", code], check=False).returncode == 0


def test_e16_t03_batch_results_select_the_sequence_and_the_last_step_is_drawn() -> None:
    """A list of posteriors (a batch) is indexed by `sequence=`; the last one-step segment is drawn."""
    import dataclasses

    p0, d0 = plot_cases.posterior(120)
    p1, d1 = plot_cases.posterior(60)
    last = dataclasses.replace(p1, segments=[*p1.segments[:-1], (59, 59, 1)])
    ax = plot.regimes.segments([p0, last], sequence=1)
    widths = [patch.get_width() for patch in ax.patches]
    assert min(widths) > 0
    plot.regimes.observations([p0, p1], [d0, d1], 0, ax=None, sequence=1)
    ax2 = plot.regimes.probabilities([p0, p1], sequence=1)
    assert ax2.get_xlim()[1] < 70  # the 60-step sequence, not the 120-step one
    sampled, _ = plot_cases.posterior(with_samples=True)
    only_samples = dataclasses.replace(sampled, boundary_prob=None)
    strip = plot.regimes.segments(only_samples)  # the strip is built from `path_samples`
    assert strip.collections
