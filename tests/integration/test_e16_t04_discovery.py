"""E16-T04: entry-point plug-in discovery, the example von Mises plug-in, `plugins list`, `new-family`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML
from typer.testing import CliRunner

from hsmmkit.cli.app import app
from hsmmkit.scaffold import new_family
from hsmmkit.utils.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "plugins" / "hsmmkit-vonmises"
_runner = CliRunner()


def _run(
    code_or_args: list[str], site: Path | None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if site is not None:
        env["PYTHONPATH"] = os.pathsep.join([str(site), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return subprocess.run(
        [sys.executable, *code_or_args], capture_output=True, text=True, env=env, cwd=cwd, check=False
    )


def _fake_dist(
    site: Path, dist: str, version: str, entries: dict[str, dict[str, str]], files: dict[str, str]
) -> None:
    """A minimal installed distribution: `.dist-info` with `entry_points.txt`, plus module files."""
    info = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n", encoding="utf-8"
    )
    text = "".join(
        f"[{group}]\n" + "".join(f"{n} = {v}\n" for n, v in items.items()) + "\n"
        for group, items in entries.items()
    )
    (info / "entry_points.txt").write_text(text, encoding="utf-8")
    for rel, body in files.items():
        path = site / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body), encoding="utf-8")


@pytest.fixture(scope="module")
def vonmises_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The example plug-in installed into a temporary directory (built wheel; fake dist-info if offline)."""
    site = tmp_path_factory.mktemp("vm_site")
    built = subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--target", str(site), str(EXAMPLE)],
        capture_output=True,
        text=True,
        check=False,
    )
    if built.returncode != 0:  # no build backend reachable: install the sources the way a wheel would
        src = EXAMPLE / "src" / "hsmmkit_vonmises"
        _fake_dist(
            site,
            "hsmmkit-vonmises",
            "0.1.0",
            {"hsmmkit.emission": {"vonmises": "hsmmkit_vonmises.family:VonMisesFamily"}},
            {str(p.relative_to(EXAMPLE / "src")): p.read_text(encoding="utf-8") for p in src.rglob("*.py")},
        )
    return site


def test_e16_t04_installed_plugin_is_listed_without_importing_and_loads_on_get(vonmises_site: Path) -> None:
    """AC1 (discovery) and AC4: `names()` lists the plug-in with no module import; `get` imports it."""
    code = textwrap.dedent(
        """
        import json, sys
        from hsmmkit.plugins import REGISTRY
        names = REGISTRY.names("emission")
        before = "hsmmkit_vonmises" in sys.modules
        cls = REGISTRY.get("emission", "vonmises")
        infos = [(i.name, i.distribution, i.version, i.status) for i in REGISTRY.plugin_infos("emission")]
        print(json.dumps({"listed": "vonmises" in names, "imported_before_get": before,
                          "imported_after_get": "hsmmkit_vonmises" in sys.modules,
                          "cls": cls.__name__, "infos": infos}))
        """
    )
    out = _run(["-c", code], vonmises_site)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["listed"] is True
    assert got["imported_before_get"] is False
    assert got["imported_after_get"] is True
    assert got["cls"] == "VonMisesFamily"
    assert got["infos"] == [["vonmises", "hsmmkit-vonmises", "0.1.0", "loaded"]]


def test_e16_t04_installed_plugin_passes_the_contract_suite(vonmises_site: Path) -> None:
    """AC1: `pytest --pyargs hsmmkit_vonmises` (the plug-in's own `family_contract` test) passes."""
    out = _run(
        ["-m", "pytest", "--pyargs", "hsmmkit_vonmises", "-q", "-p", "no:cacheprovider", "-n", "0"],
        vonmises_site,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-1000:]
    assert " passed" in out.stdout


def test_e16_t04_a_config_with_the_plugin_family_fits_and_decodes(
    vonmises_site: Path, tmp_path: Path
) -> None:
    """AC1: `emission.family: vonmises` runs `fit` and `decode` end to end through the CLI."""
    rng = np.random.default_rng(0)
    state, rows = 0, []
    for _ in range(400):
        rows.append(rng.vonmises((-1.0, 1.2)[state], (4.0, 6.0)[state]))
        if rng.random() < 1 / 40:
            state = 1 - state
    times = pd.bdate_range("2020-01-01", periods=len(rows))
    pd.DataFrame({"t": times.strftime("%Y-%m-%d"), "x": rows}).to_csv(tmp_path / "data.csv", index=False)
    raw = {
        "schema_version": 1,
        "project": {"name": "vm_demo", "seed": 3, "output_dir": str(tmp_path / "runs")},
        "data": {
            "source": {
                "kind": "csv",
                "path": str(tmp_path / "data.csv"),
                "observation_columns": ["x"],
                "time_column": "t",
            },
            "clock": "steps",
        },
        "model": {
            "n_states": 2,
            "initial_state": "uniform",
            "emission": {
                "family": "vonmises",
                "params": {
                    "mean": {"mode": "free", "init": [-0.8, 0.8]},
                    "kappa": {"mode": "free", "init": [3.0, 3.0]},
                },
            },
            "duration": {
                "family": "geometric",
                "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [30.0, 30.0]}},
            },
            "transition": {"mode": "jump", "order": 1},
        },
        "estimation": {
            "method": "map",
            "restarts": 1,
            "max_iter": 80,
            "init": ["rolling_kmeans"],
            "device": "cpu",
        },
        "forecast": {"horizon": 1, "n_sim": 20, "quantiles": [0.1, 0.5, 0.9]},
        "evaluation": {
            "metrics": ["bic"],
            "backtest": {
                "scheme": "expanding",
                "initial_train_steps": 200,
                "refit_every_steps": 100,
                "horizons": [1],
                "embargo_steps": 0,
            },
        },
        "output": {"write": ["posterior"]},
    }
    config = tmp_path / "config.yaml"
    with config.open("w", encoding="utf-8") as fh:
        YAML(typ="safe").dump(raw, fh)
    cli = "from hsmmkit.cli.app import app, run; run(app)"
    out = tmp_path / "out"
    fit = _run(["-c", cli, "--out", str(out), "fit", str(config)], vonmises_site)
    assert fit.returncode == 0, fit.stdout + fit.stderr
    model = out / "vm_demo.hsmm"
    assert model.is_dir()
    dec = _run(["-c", cli, "--out", str(out), "decode", str(config), "--model", str(model)], vonmises_site)
    assert dec.returncode == 0, dec.stdout + dec.stderr
    posterior = next(out.glob("posterior*"))
    assert posterior.stat().st_size > 0


def test_e16_t04_plugins_list_shows_core_and_plugin_components(vonmises_site: Path) -> None:
    """`hsmmkit plugins list --kind emission` lists the plug-in with distribution, version and status."""
    cli = "from hsmmkit.cli.app import app, run; run(app)"
    out = _run(["-c", cli, "plugins", "list", "--kind", "emission"], vonmises_site)
    assert out.returncode == 0, out.stderr
    rows = [line.split() for line in out.stdout.splitlines()]
    assert ["emission", "vonmises", "hsmmkit-vonmises", "0.1.0", "loaded"] in rows
    assert any(r[:2] == ["emission", "gaussian"] and r[-1] == "core" for r in rows)
    bad = _run(["-c", cli, "plugins", "list", "--kind", "nonsense"], vonmises_site)
    assert bad.returncode == 2


def test_e16_t04_duplicate_names_across_distributions_are_a_config_error(tmp_path: Path) -> None:
    """AC2: two distributions offering one name -> `ConfigError` naming both; also a clash with the core."""
    body = "class F:\n    pass\n"
    _fake_dist(
        tmp_path, "alpha-pkg", "1.0", {"hsmmkit.emission": {"dup": "alpha_mod:F"}}, {"alpha_mod.py": body}
    )
    _fake_dist(
        tmp_path, "beta-pkg", "2.0", {"hsmmkit.emission": {"dup": "beta_mod:F"}}, {"beta_mod.py": body}
    )
    code = (
        "from hsmmkit.plugins import REGISTRY\n"
        "from hsmmkit.utils.errors import ConfigError\n"
        "print('OK', REGISTRY.get('emission', 'student_t').__name__)\n"  # unrelated names keep working
        "for name in ('dup', 'gaussian'):\n"
        "    try:\n        REGISTRY.get('emission', name)\n"
        "    except ConfigError as e:\n        print('ERR', e)\n"
    )
    out = _run(["-c", code], tmp_path)
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout
    assert "ERR" in out.stdout
    assert "alpha-pkg 1.0" in out.stdout
    assert "beta-pkg 2.0" in out.stdout
    clash = tmp_path / "clash"
    _fake_dist(
        clash, "clash-pkg", "0.3", {"hsmmkit.emission": {"gaussian": "clash_mod:F"}}, {"clash_mod.py": body}
    )
    out = _run(["-c", code], clash)
    assert "OK" in out.stdout
    assert "ERR" in out.stdout
    assert "clash-pkg 0.3" in out.stdout
    assert "hsmmkit.core" in out.stdout


def test_e16_t04_import_hsmmkit_never_runs_discovery(tmp_path: Path) -> None:
    """A broken installation (duplicate names) must not break `import hsmmkit`; discovery waits for use."""
    body = "class F:\n    pass\n"
    _fake_dist(
        tmp_path, "alpha-pkg", "1.0", {"hsmmkit.emission": {"dup": "alpha_mod:F"}}, {"alpha_mod.py": body}
    )
    _fake_dist(
        tmp_path, "beta-pkg", "2.0", {"hsmmkit.emission": {"dup": "beta_mod:F"}}, {"beta_mod.py": body}
    )
    code = (
        "import hsmmkit, hsmmkit.cli.app\n"
        "from hsmmkit.plugins import REGISTRY\n"
        "assert REGISTRY._discovered is False\n"
        "REGISTRY.names('emission')\n"
        "print('names ok')\n"
    )
    out = _run(["-c", code], tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["names", "ok"]  # discovery does not fail as a whole: only the name does


def test_e16_t04_a_plugin_with_an_import_error_is_listed_failed_and_raises_only_when_used(
    tmp_path: Path,
) -> None:
    """AC2: the broken plug-in is listed (`failed to load`); only `get` raises, naming its distribution."""
    _fake_dist(
        tmp_path,
        "broken-pkg",
        "0.9",
        {"hsmmkit.metric": {"brokenmetric": "broken_mod:M"}},
        {"broken_mod.py": "import module_that_does_not_exist\n"},
    )
    code = textwrap.dedent(
        """
        import sys
        from hsmmkit.plugins import REGISTRY
        from hsmmkit.utils.errors import ConfigError
        assert "brokenmetric" in REGISTRY.names("metric")
        assert "broken_mod" not in sys.modules
        try:
            REGISTRY.get("metric", "brokenmetric")
        except ConfigError as e:
            print("RAISED", e)
        print([i.status for i in REGISTRY.plugin_infos("metric")])
        """
    )
    out = _run(["-c", code], tmp_path)
    assert out.returncode == 0, out.stderr
    assert "RAISED" in out.stdout
    assert "broken-pkg 0.9" in out.stdout
    assert "failed to load" in out.stdout
    cli = "from hsmmkit.cli.app import app, run; run(app)"
    listed = _run(["-c", cli, "plugins", "list", "--kind", "metric"], tmp_path)
    assert listed.returncode == 0, listed.stderr
    assert any("brokenmetric" in line and "failed to load" in line for line in listed.stdout.splitlines())


@pytest.mark.parametrize("kind", ["emission", "duration"])
def test_e16_t04_new_family_scaffold_passes_its_own_tests(kind: str, tmp_path: Path) -> None:
    """AC3: `new-family foo` writes a package whose tests pass immediately (and registers an entry point)."""
    result = _runner.invoke(app, ["new-family", "foo_bar", "--kind", kind, "--dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    pkg = tmp_path / "hsmmkit-foo-bar"
    toml = (pkg / "pyproject.toml").read_text(encoding="utf-8")
    assert f'[project.entry-points."hsmmkit.{kind}"]' in toml
    assert 'foo_bar = "hsmmkit_foo_bar.family:FooBarFamily"' in toml
    assert "{{" not in "".join(p.read_text(encoding="utf-8") for p in pkg.rglob("*") if p.is_file())
    out = _run(
        [
            "-m",
            "pytest",
            str(pkg / "src" / "hsmmkit_foo_bar" / "tests"),
            "-q",
            "-p",
            "no:cacheprovider",
            "-n",
            "0",
        ],
        pkg / "src",
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-1000:]
    assert " passed" in out.stdout


def test_e16_t04_new_family_refuses_bad_names_kinds_and_existing_directories(tmp_path: Path) -> None:
    """Invalid names / kinds and an existing target are `ConfigError`s (exit code 2 on the CLI)."""
    for bad in ("Foo", "1abc", "a-b", ""):
        with pytest.raises(ConfigError, match="invalid family name"):
            new_family(bad, directory=tmp_path)
    with pytest.raises(ConfigError, match="unknown kind"):
        new_family("foo", kind="metric", directory=tmp_path)
    for taken in ("gaussian", "class"):
        with pytest.raises(ConfigError):  # a registered component name / a Python keyword
            new_family(taken, directory=tmp_path)
    new_family("foo", directory=tmp_path)
    with pytest.raises(ConfigError, match="already exists"):
        new_family("foo", directory=tmp_path)
    result = _runner.invoke(app, ["new-family", "foo", "--dir", str(tmp_path)])
    assert result.exit_code == 2
