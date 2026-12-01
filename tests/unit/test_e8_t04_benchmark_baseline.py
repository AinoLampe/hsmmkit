"""E8-T04 follow-up: the CI benchmark baseline is the mean over several runner results."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _module() -> object:
    spec = importlib.util.spec_from_file_location(
        "make_benchmark_baseline", ROOT / "scripts" / "make_benchmark_baseline.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bench(path: Path, means: dict[str, float]) -> Path:
    path.write_text(json.dumps({"benchmarks": [{"name": n, "stats": {"mean": m}} for n, m in means.items()]}))
    return path


def test_e8_t04_baseline_averages_runs_and_keeps_only_common_benchmarks(tmp_path: Path) -> None:
    """The entry is the mean of the per-run means; a benchmark missing from one run is left out."""
    module = _module()
    one = _bench(tmp_path / "a.json", {"x": 1.0, "y": 4.0, "only_a": 9.0})
    two = _bench(tmp_path / "b.json", {"x": 3.0, "y": 4.0})
    built = module.build([one, two])  # type: ignore[attr-defined]
    assert built == [{"name": "x", "mean": 2.0}, {"name": "y", "mean": 4.0}]


def test_e8_t04_committed_baseline_has_the_runner_and_benchmark_entries() -> None:
    """E17-T03 format: `{"runner": {...hardware...}, "benchmarks": [{name, mean}]}` with positive means."""
    document = json.loads((ROOT / "benchmarks" / "baseline.json").read_text())
    assert set(document) == {"runner", "benchmarks"}
    assert {"cpu", "cores", "system", "python"} <= set(document["runner"])
    entries = document["benchmarks"]
    assert entries
    assert all(set(e) == {"name", "mean"} and e["mean"] > 0 for e in entries)


def test_e17_t03_runner_block_is_read_from_machine_info(tmp_path: Path) -> None:
    """`runner_of` reduces `machine_info` to the stable hardware fields."""
    module = _module()
    path = tmp_path / "m.json"
    path.write_text(
        json.dumps(
            {
                "machine_info": {
                    "cpu": {"brand_raw": "Some CPU", "count": 8},
                    "system": "Linux",
                    "release": "6.1",
                    "python_version": "3.13.1",
                    "machine": "x86_64",
                },
                "benchmarks": [],
            }
        )
    )
    runner = module.runner_of(path)  # type: ignore[attr-defined]
    assert runner == {
        "cpu": "Some CPU",
        "cores": 8,
        "system": "Linux 6.1",
        "python": "3.13.1",
        "machine": "x86_64",
    }
