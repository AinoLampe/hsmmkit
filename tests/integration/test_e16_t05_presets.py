"""E16-T05: the four core presets validate with every gate open and fit on their synthetic fixtures."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hsmmkit.cli.app import app
from hsmmkit.config import gates
from hsmmkit.config.yaml_io import load_config
from hsmmkit.presets import get_preset, list_presets, write_preset
from hsmmkit.project import Project

runner = CliRunner()
CORE = (
    "core/counts_poisson_hazard",
    "core/msar2_hamilton",
    "core/segmentation_gaussian_ltr",
    "core/two_regime_gaussian",
)


@pytest.fixture
def in_dir(tmp_path: Path) -> Iterator[Path]:
    """Run the test with `tmp_path` as the working directory (preset data paths are relative)."""
    old = Path.cwd()
    os.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        os.chdir(old)


def test_e16_t05_presets_list_shows_all_four_core_presets() -> None:
    """AC1: `hsmmkit presets list` and the registry show the four core presets."""
    res = runner.invoke(app, ["presets", "list"])
    assert res.exit_code == 0, res.output
    for name in CORE:
        assert name in res.output
    assert {p.name for p in list_presets()} >= set(CORE)


@pytest.mark.parametrize("name", CORE)
def test_e16_t05_each_preset_validates_and_no_gate_is_open(name: str, in_dir: Path) -> None:
    """AC1: `validate-config` accepts the preset, `GATES` is empty and the preset uses no gated feature."""
    write_preset(name, in_dir, seed=0)
    path = in_dir / f"{name.rpartition('/')[2]}.yaml"
    assert runner.invoke(app, ["validate-config", str(path)]).exit_code == 0
    assert gates.GATES == {}
    assert gates.used_gates(load_config(path)) == []


def _shrink(path: Path, column: str, keep: int) -> None:
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    ids = sorted(frame[column].unique())[:keep]
    small = frame[frame[column].isin(ids)]
    if path.suffix == ".parquet":
        small.to_parquet(path, index=False)
    else:
        small.to_csv(path, index=False)


@pytest.mark.parametrize(
    ("name", "overrides", "shrink"),
    [
        ("core/two_regime_gaussian", {"estimation.restarts": 1, "estimation.max_iter": 60}, None),
        ("core/msar2_hamilton", {"estimation.restarts": 1, "estimation.max_iter": 60}, None),
        (
            "core/counts_poisson_hazard",
            {"estimation.restarts": 1, "estimation.max_iter": 40},
            ("data/unit_counts.csv", "unit_id", 8),
        ),
        (
            "core/segmentation_gaussian_ltr",
            {"estimation.restarts": 1, "estimation.max_iter": 6},
            ("data/sensor_windows.parquet", "session_id", 8),
        ),
    ],
)
def test_e16_t05_smoke_fit_of_each_preset(
    name: str, overrides: dict[str, object], shrink: tuple[str, str, int] | None, in_dir: Path
) -> None:
    """AC1: the preset builds its model and fits its fixture (reduced restarts, iterations and sequences)."""
    write_preset(name, in_dir, seed=0)
    if shrink is not None:
        _shrink(in_dir / shrink[0], shrink[1], shrink[2])
    project = Project.from_yaml(in_dir / f"{name.rpartition('/')[2]}.yaml", overrides, out_dir=in_dir / "out")
    fit = project.fit()
    assert np.isfinite(fit.loglik)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in fit.params.values())


def test_e16_t05_counts_fixture_is_absorbing_and_deterministic() -> None:
    """Every unit ends in the absorbing failed state or is censored before it; no unit leaves `failed`."""
    fixture = get_preset("core/counts_poisson_hazard").fixture
    assert fixture is not None
    frame = fixture(3)["data/unit_counts.csv"]
    assert list(frame.columns) == ["unit_id", "date", "count", "state"]
    assert frame["unit_id"].nunique() == 30
    for _, unit in frame.groupby("unit_id"):
        state = unit["state"].to_numpy()
        assert state[0] == 0
        assert np.all(np.diff(state) >= 0), "states only move forward"
        assert len(state) == 150
    again = fixture(3)["data/unit_counts.csv"]
    pd.testing.assert_frame_equal(frame, again)
    assert (frame["count"] >= 0).all()


def test_e16_t05_msar2_fixture_shape_and_truth() -> None:
    """One series of 1000 steps, two regimes, deterministic; the expansion regime is the longer one."""
    fixture = get_preset("core/msar2_hamilton").fixture
    assert fixture is not None
    frame = fixture(2)["data/msar2_series.csv"]
    assert len(frame) == 1000
    assert set(frame["regime"].unique()) == {0, 1}
    assert (frame["regime"] == 1).mean() > 0.5
    pd.testing.assert_frame_equal(frame, fixture(2)["data/msar2_series.csv"])


def test_e16_t05_segmentation_fixture_carries_the_complete_truth() -> None:
    """The `regime` column is complete (no NaN) and agrees with the partial `activity` labels."""
    frame = get_preset("core/segmentation_gaussian_ltr").fixture(1)["data/sensor_windows.parquet"]  # type: ignore[misc]
    assert frame["regime"].notna().all()
    labelled = frame["activity"].notna()
    np.testing.assert_array_equal(
        frame.loc[labelled, "activity"].to_numpy(), frame.loc[labelled, "regime"].to_numpy()
    )
